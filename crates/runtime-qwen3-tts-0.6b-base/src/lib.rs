//! The driver of `qwen3-tts:0.6b:base`: text and a recording of a voice in, that
//! voice saying the text out. Without a recording it uses the default one that
//! `pull` puts beside it. Every file it needs there is called `<model>.<file>`,
//! where `<model>` is the name of the quantization, such as
//! `qwen3-tts-0.6b-base-I4`.
//!
//! One executable holds the eight compiled models of the catalog entry and calls
//! them as the publisher's reference script (`inference.py`) does:
//!
//! 1. `speaker_encoder` and `tok_encoder` describe the reference recording.
//! 2. `text_embed`, `codec_embed` and `residual_embed` build the prompt.
//! 3. Frame by frame, `talker_cache` gives the scores of the first code, and
//!    `qwen.mlir` runs `code_predictor` for the other fifteen, until the talker
//!    says it is done. This runtime picks every code from its scores.
//! 4. `tok_decoder` turns the codes into audio.
//!
//! `onnxtore pull` links this runtime with the models into one program, whose IR
//! calls `onnxtore_driver_qwen3_tts_0_6b_base` with them in the order of the
//! catalog. `qwen.mlir` is compiled together with `code_predictor`, and calls
//! back [`onnxtore_host_pick_code`]. Every quantization of the model is linked
//! with this runtime.

use std::cell::RefCell;
use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};

mod display;
mod record;

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use console::style;
use display::{Display, Stage};
use record::Record;

use runtime::driver::Run;
use runtime::model::{Value, call};
use runtime::tokenizer::Tokenizer;
use runtime::{Runtime, Tensor, audio, host, linked, pool, timings};

/// The catalog slug of the model this drives.
const SLUG: &str = "qwen3-tts:0.6b:base";

/// Samples per second of the models' audio.
const RATE: u32 = 24_000;
/// `tok_encoder` takes exactly one second.
const ENCODER_SAMPLES: usize = 24_000;
/// `tok_decoder` takes exactly this many frames, giving `FRAME_SAMPLES` each.
const DECODER_FRAMES: usize = 25;
const FRAME_SAMPLES: usize = 1920;
/// Codes per frame.
const GROUPS: usize = 16;
/// Width of the talker's embeddings.
const HIDDEN: usize = 1024;
const LAYERS: usize = 28;
/// A key and a value per layer, each `1 x HEADS x length x HEAD`.
const PAST: usize = 2 * LAYERS;
const HEADS: i64 = 8;
const HEAD: i64 = 128;
const REPETITION_PENALTY: f64 = 1.05;

/// The models, in the order they first run.
#[derive(Clone, Copy)]
enum Model {
    SpeakerEncoder,
    TokEncoder,
    TextEmbed,
    CodecEmbed,
    ResidualEmbed,
    TalkerCache,
    /// `qwen.mlir`, with the code predictor.
    Qwen,
    TokDecoder,
}

impl Model {
    const ALL: [Model; 8] = [
        Model::SpeakerEncoder,
        Model::TokEncoder,
        Model::TextEmbed,
        Model::CodecEmbed,
        Model::ResidualEmbed,
        Model::TalkerCache,
        Model::Qwen,
        Model::TokDecoder,
    ];

    fn name(self) -> &'static str {
        match self {
            Model::SpeakerEncoder => "speaker_encoder",
            Model::TokEncoder => "tok_encoder",
            Model::TextEmbed => "text_embed",
            Model::CodecEmbed => "codec_embed",
            Model::ResidualEmbed => "residual_embed",
            Model::TalkerCache => "talker_cache",
            Model::Qwen => "qwen",
            Model::TokDecoder => "tok_decoder",
        }
    }
}

/// The entry point of every model, and how many operations a run of it performs,
/// both in the order of [`Model::ALL`].
struct Programs {
    runs: [Run; 8],
    operations: [u64; 8],
    /// The file names of each model's weights.
    weights: [Vec<String>; 8],
}

impl Programs {
    /// `linked` is in the order of [`Model::ALL`].
    fn read(linked: &[linked::Model; 8]) -> Result<Self, String> {
        let mut operations = [0; 8];
        let mut weights: [Vec<String>; 8] = Default::default();
        for (i, (model, linked)) in Model::ALL.iter().zip(linked).enumerate() {
            let field = |key| {
                linked
                    .info
                    .lines()
                    .find_map(|l| l.strip_prefix(key)?.strip_prefix('\t'))
                    .ok_or_else(|| format!("{} does not state its {key}", model.name()))
            };
            operations[i] = field("operations")?
                .parse()
                .map_err(|_| format!("{} miscounts its operations", model.name()))?;
            // A model linked from several has a file for each.
            field("weights")?;
            weights[i] = linked
                .info
                .lines()
                .filter_map(|l| l.strip_prefix("weights\t"))
                .map(str::to_string)
                .collect();
        }
        Ok(Self {
            runs: std::array::from_fn(|i| linked[i].run),
            operations,
            weights,
        })
    }
}

/// The ids the prompt is made of, from `config.json`.
struct Config {
    tts_bos: i64,
    tts_eos: i64,
    tts_pad: i64,
    codec_bos: i64,
    codec_eos: i64,
    codec_pad: i64,
    think: i64,
    nothink: i64,
    think_bos: i64,
    think_eos: i64,
    /// Entries of the first code book.
    vocabulary: usize,
    languages: Vec<(String, i64)>,
}

impl Config {
    fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let talker = &root["talker_config"];
        let number = |object: &serde_json::Value, key: &str| {
            object[key]
                .as_i64()
                .ok_or_else(|| format!("{} has no {key}", path.display()))
        };
        let languages = talker["codec_language_id"]
            .as_object()
            .ok_or("the configuration lists no languages")?
            .iter()
            // Dialects belong to other variants of the model.
            .filter_map(|(name, id)| Some((name.clone(), id.as_i64()?)))
            .collect();
        Ok(Self {
            tts_bos: number(&root, "tts_bos_token_id")?,
            tts_eos: number(&root, "tts_eos_token_id")?,
            tts_pad: number(&root, "tts_pad_token_id")?,
            codec_bos: number(talker, "codec_bos_id")?,
            codec_eos: number(talker, "codec_eos_token_id")?,
            codec_pad: number(talker, "codec_pad_id")?,
            think: number(talker, "codec_think_id")?,
            nothink: number(talker, "codec_nothink_id")?,
            think_bos: number(talker, "codec_think_bos_id")?,
            think_eos: number(talker, "codec_think_eos_id")?,
            vocabulary: number(talker, "vocab_size")? as usize,
            languages,
        })
    }
}

/// A sequence of embeddings, `HIDDEN` values each.
#[derive(Clone, Default)]
struct Sequence(Vec<f32>);

impl Sequence {
    fn new(tensor: &Value) -> Result<Self, String> {
        let values = tensor.to_f32()?;
        match values.len() % HIDDEN {
            0 => Ok(Self(values)),
            _ => Err(format!("unexpected embedding shape {:?}", tensor.dims())),
        }
    }

    fn len(&self) -> usize {
        self.0.len() / HIDDEN
    }

    /// The embeddings `from..to`.
    fn part(&self, from: usize, to: usize) -> Self {
        Self(self.0[from * HIDDEN..to * HIDDEN].to_vec())
    }

    fn join(parts: &[&Sequence]) -> Self {
        Self(parts.iter().flat_map(|p| p.0.iter().copied()).collect())
    }

    /// Adds `other`, repeating it if it is a single embedding.
    fn add(&self, other: &Self) -> Self {
        assert!(other.len() == self.len() || other.len() == 1);
        let sum = self
            .0
            .iter()
            .enumerate()
            .map(|(i, v)| v + other.0[i % other.0.len()])
            .collect();
        Self(sum)
    }

    fn tensor(&self) -> Value {
        Tensor::from_f32(&[1, self.len() as i64, HIDDEN as i64], &self.0)
    }
}

/// The eight compiled models, their weights loaded once.
struct Models {
    runtime: Runtime,
    programs: Programs,
    display: Display,
}

impl Models {
    fn run(&mut self, model: Model, inputs: &[&Value], outputs: usize) -> Vec<Value> {
        let runtime = &mut self.runtime;
        let program = self.programs.runs[model as usize];
        self.display.follow(|| {
            // SAFETY: every call below passes the model's own number of tensors.
            unsafe { call(runtime, program, inputs, outputs) }
        })
    }

    fn one(&mut self, model: Model, input: &Value) -> Value {
        self.run(model, &[input], 1).remove(0)
    }

    fn text(&mut self, ids: &[i64]) -> Result<Sequence, String> {
        let ids = Tensor::from_i64(&[1, ids.len() as i64], ids);
        Sequence::new(&self.one(Model::TextEmbed, &ids))
    }

    fn codec(&mut self, ids: &[i64]) -> Result<Sequence, String> {
        let ids = Tensor::from_i64(&[1, ids.len() as i64], ids);
        Sequence::new(&self.one(Model::CodecEmbed, &ids))
    }

    /// One embedding per frame of sixteen codes.
    fn frames(&mut self, codes: &[i64]) -> Result<Sequence, String> {
        let dims = [(codes.len() / GROUPS) as i64, GROUPS as i64];
        let codes = Tensor::from_i64(&dims, codes);
        Sequence::new(&self.one(Model::ResidualEmbed, &codes))
    }

    /// A frame of sixteen codes, given its first in `begun`: `qwen.mlir` has
    /// the others picked one by one, by [`onnxtore_host_pick_code`].
    fn complete(
        &mut self,
        hidden: &Value,
        begun: &Value,
        frame: usize,
        sampler: &mut Sampler,
        record: &mut Record,
    ) -> Result<[i64; GROUPS], String> {
        // Lent to the host function for as long as the module runs.
        CHOOSING.set(Some(Choosing {
            sampler: *sampler,
            record: std::mem::replace(record, Record::off()),
            frame,
            failed: None,
        }));
        let codes = self.run(Model::Qwen, &[hidden, begun], 1).remove(0);
        let choosing = CHOOSING.take().ok_or("the choices were lost")?;
        *sampler = choosing.sampler;
        *record = choosing.record;
        if let Some(error) = choosing.failed {
            return Err(error);
        }
        let codes = codes.to_i64()?;
        codes
            .try_into()
            .map_err(|_| "a frame of another size".to_string())
    }

    /// The speaker embedding and the codes of the reference recording.
    fn reference(&mut self, samples: &[f32]) -> Result<(Sequence, Vec<i64>), String> {
        let length = samples.len() as i64;
        let wave = Tensor::from_f32(&[1, length], samples);
        let speaker = Sequence::new(&self.one(Model::SpeakerEncoder, &wave))?;
        let mut codes = Vec::new();
        for window in samples.chunks(ENCODER_SAMPLES) {
            let mut second = window.to_vec();
            second.resize(ENCODER_SAMPLES, 0.0);
            let second = Tensor::from_f32(&[1, 1, ENCODER_SAMPLES as i64], &second);
            codes.extend(self.one(Model::TokEncoder, &second).to_i64()?);
        }
        Ok((speaker, codes))
    }

    /// Audio for `frames` of codes, decoded a fixed length at a time.
    fn decode(&mut self, codes: &[i64]) -> Result<Vec<f32>, String> {
        let mut wave = Vec::new();
        for chunk in codes.chunks(DECODER_FRAMES * GROUPS) {
            let frames = chunk.len() / GROUPS;
            // A short last chunk is repeated to length and its audio cut.
            let full: Vec<i64> = (0..DECODER_FRAMES * GROUPS)
                .map(|i| chunk[(i / GROUPS % frames) * GROUPS + i % GROUPS])
                .collect();
            let full = Tensor::from_i64(&[1, DECODER_FRAMES as i64, GROUPS as i64], &full);
            let audio = self.one(Model::TokDecoder, &full).to_f32()?;
            let keep = frames * FRAME_SAMPLES;
            wave.extend_from_slice(audio.get(..keep).ok_or("the decoder gave too little")?);
        }
        Ok(wave)
    }
}

/// The talker with everything it remembers.
struct Talker {
    past: Vec<Value>,
    length: usize,
}

impl Talker {
    fn new() -> Self {
        let empty = Tensor::from_f32(&[1, HEADS, 0, HEAD], &[]);
        Self {
            past: vec![empty; PAST],
            length: 0,
        }
    }

    /// Feeds `input` and returns the first code's scores and the hidden state at
    /// its last position.
    fn step(&mut self, models: &mut Models, input: &Sequence) -> Result<(Vec<f32>, Value), String> {
        let (length, total) = (input.len(), self.length + input.len());
        let positions: Vec<i64> = (0..3)
            .flat_map(|_| (self.length..total).map(|p| p as i64))
            .collect();
        let embeds = input.tensor();
        let positions = Tensor::from_i64(&[3, 1, length as i64], &positions);
        let mask = Tensor::from_i64(&[1, total as i64], &vec![1; total]);
        let mut inputs = vec![&embeds, &positions, &mask];
        inputs.extend(&self.past);
        let mut outputs = models.run(Model::TalkerCache, &inputs, 2 + PAST);
        self.past = outputs.split_off(2);
        self.length = total;
        let logits = outputs[0].to_f32()?;
        let hidden = outputs[1].to_f32()?;
        let last = Tensor::from_f32(&[1, HIDDEN as i64], &hidden[hidden.len() - HIDDEN..]);
        Ok((logits, last))
    }
}

/// How codes are chosen from their scores.
#[derive(Clone, Copy)]
struct Sampler {
    /// `None` always takes the best.
    random: Option<u64>,
    temperature: f64,
    top_k: usize,
}

impl Sampler {
    /// SplitMix64, as a number in `[0, 1)`.
    fn uniform(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick(&mut self, scores: &[f64]) -> usize {
        // The first of the largest.
        let best = (1..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        let Some(state) = &mut self.random else {
            return best;
        };
        if self.temperature <= 0.0 {
            return best;
        }
        let mut scaled: Vec<f64> = scores.iter().map(|s| s / self.temperature).collect();
        if self.top_k > 0 && self.top_k < scaled.len() {
            let mut ordered = scaled.clone();
            ordered.sort_by(|a, b| b.total_cmp(a));
            let lowest = ordered[self.top_k - 1];
            for s in &mut scaled {
                if *s < lowest {
                    *s = f64::NEG_INFINITY;
                }
            }
        }
        let largest = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scaled.iter().map(|s| (s - largest).exp()).collect();
        let mut target = Self::uniform(state) * weights.iter().sum::<f64>();
        for (i, weight) in weights.iter().enumerate() {
            target -= weight;
            if target < 0.0 {
                return i;
            }
        }
        best
    }
}

/// What the codes of a frame are picked with, while `qwen.mlir` runs.
struct Choosing {
    sampler: Sampler,
    record: Record,
    frame: usize,
    /// The first thing to go wrong, for whoever runs the module to report.
    failed: Option<String>,
}

impl Choosing {
    /// The code at `position` of the frame, given its scores.
    fn pick(&mut self, scores: &Value, position: &Value) -> Result<i64, String> {
        let own = scores.to_f32()?;
        let position = *position.to_i64()?.first().ok_or("no position")?;
        let scores: Vec<f64> = own.iter().map(|s| f64::from(*s)).collect();
        let picked = self.sampler.pick(&scores);
        let name = format!("frame {} code {position}", self.frame);
        Ok(self.record.choice(&name, &own, &scores, picked)? as i64)
    }
}

thread_local! {
    /// A module calls its host functions on the thread that runs it.
    static CHOOSING: RefCell<Option<Choosing>> = const { RefCell::new(None) };
}

/// `@pick_code` of `qwen.mlir`.
///
/// # Safety
///
/// As [`host::answer`] requires, of two inputs, the scores and the position, and
/// one output, the code.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn onnxtore_host_pick_code(
    _: *mut Runtime,
    inputs: *const *mut Tensor,
    outputs: *mut *mut Tensor,
) {
    let pick = |[scores, position]: [Value; 2]| {
        let code = CHOOSING.with_borrow_mut(|choosing| {
            let choosing = choosing.as_mut().expect("a frame is being completed");
            choosing.pick(&scores, &position).unwrap_or_else(|error| {
                choosing.failed.get_or_insert(error);
                0
            })
        });
        [Tensor::from_i64(&[1, 1], &[code])]
    };
    // SAFETY: the caller's.
    unsafe { host::answer(inputs, outputs, pick) }
}

struct Request<'a> {
    text: &'a str,
    reference_text: &'a str,
    language: Option<i64>,
    max_frames: usize,
}

/// The ids of `text` in the chat template.
fn assistant(tokenizer: &Tokenizer, text: &str, reply: bool) -> Result<Vec<i64>, String> {
    let mut full = format!("<|im_start|>assistant\n{text}<|im_end|>\n");
    if reply {
        full += "<|im_start|>assistant\n";
    }
    tokenizer.encode(&full)
}

/// Generates the codes of the requested speech, sixteen per frame.
fn generate(
    models: &mut Models,
    config: &Config,
    tokenizer: &Tokenizer,
    request: &Request,
    sampler: &mut Sampler,
    reference: &[f32],
    record: &mut Record,
) -> Result<Vec<i64>, String> {
    let ids = assistant(tokenizer, request.text, true)?;
    if ids.len() < 9 {
        return Err("the text is too short".into());
    }
    let reference_ids = assistant(tokenizer, request.reference_text, false)?;
    // Without the template around them.
    let reference_ids = &reference_ids[3..reference_ids.len().saturating_sub(2).max(3)];
    let text_ids = &ids[3..ids.len() - 5];

    // How long the speech will be is only known when it ends; the reference's
    // pace gives the guess the display starts from.
    let seconds = reference.len() as f64 / f64::from(RATE);
    let pace = seconds * 12.5 / reference_ids.len().max(1) as f64;
    let guess = ((pace * text_ids.len() as f64).round() as u64).clamp(1, request.max_frames as u64);
    let counts = models.programs.operations;
    let operations = |model: Model| counts[model as usize];
    let windows = reference.len().div_ceil(ENCODER_SAMPLES) as u64;
    let display = models.display.clone();

    display.stage(
        Stage::Listen,
        operations(Model::SpeakerEncoder) + windows * operations(Model::TokEncoder),
    );
    let (speaker, reference_codes) = models.reference(reference)?;
    let speaker = record
        .floats("speaker", &speaker.0)?
        .map_or(speaker, Sequence);
    let reference_codes = record
        .integers("reference codes", &reference_codes)?
        .unwrap_or(reference_codes);
    // The reference's frames, and the talker reading the whole prompt.
    display.stage(
        Stage::Prompt,
        3 * operations(Model::TextEmbed)
            + 4 * operations(Model::CodecEmbed)
            + operations(Model::ResidualEmbed)
            + operations(Model::TalkerCache),
    );

    let special = models.text(&[config.tts_bos, config.tts_eos, config.tts_pad])?;
    let (bos, eos, pad) = (special.part(0, 1), special.part(1, 2), special.part(2, 3));
    let prefill = match request.language {
        None => vec![config.nothink, config.think_bos, config.think_eos],
        Some(language) => vec![config.think, config.think_bos, language, config.think_eos],
    };
    let codec = Sequence::join(&[
        &models.codec(&prefill)?,
        &speaker,
        &models.codec(&[config.codec_pad, config.codec_bos])?,
    ]);

    // The role, then the codec tags and the speaker over padding.
    let role = models.text(&ids[..3])?;
    let mut padding = vec![&pad; codec.len() - 2];
    padding.push(&bos);
    let tags = Sequence::join(&padding).add(&codec.part(0, codec.len() - 1));

    // Both texts, then the reference's frames.
    let spoken = [reference_ids, text_ids].concat();
    let words = Sequence::join(&[&models.text(&spoken)?, &eos]);
    let blank = vec![config.codec_pad; words.len()];
    let words = words.add(&models.codec(&blank)?);
    let heard = Sequence::join(&[
        &models.codec(&[config.codec_bos])?,
        &models.frames(&reference_codes)?,
    ])
    .add(&pad);
    let prompt = Sequence::join(&[&role, &tags, &words, &heard]);
    // The last 1024 first codes are control codes; only the end one may be said.
    let control = config.vocabulary - 1024;
    let mut talker = Talker::new();
    let (mut logits, mut hidden) = talker.step(models, &prompt)?;
    let mut said: Vec<usize> = Vec::new();
    let mut codes = Vec::new();
    display.speaking(
        guess,
        operations(Model::TalkerCache) + operations(Model::Qwen) + operations(Model::ResidualEmbed),
    );
    for frame in 0..request.max_frames {
        // What the code predictor is given of the talker.
        if record.is_on()
            && let Some(values) =
                record.floats(&format!("frame {frame} hidden"), &hidden.to_f32()?)?
        {
            hidden = Tensor::from_f32(&[1, HIDDEN as i64], &values);
        }
        let own = &logits[logits.len() - config.vocabulary..];
        let mut scores: Vec<f64> = own.iter().map(|s| f64::from(*s)).collect();
        for (code, score) in scores.iter_mut().enumerate().skip(control) {
            if code as i64 != config.codec_eos {
                *score = f64::NEG_INFINITY;
            }
        }
        let mut penalized = said.clone();
        penalized.sort_unstable();
        penalized.dedup();
        for code in penalized {
            let score = scores[code];
            scores[code] = if score < 0.0 {
                score * REPETITION_PENALTY
            } else {
                score / REPETITION_PENALTY
            };
        }
        let picked = sampler.pick(&scores);
        let first = record.choice(&format!("frame {frame} code 0"), own, &scores, picked)?;
        if first as i64 == config.codec_eos {
            return Ok(codes);
        }
        said.push(first);

        let mut begun = [0i64; GROUPS];
        begun[0] = first as i64;
        let begun = Tensor::from_i64(&[1, GROUPS as i64], &begun);
        let group = models.complete(&hidden, &begun, frame, sampler, record)?;
        codes.extend(group);
        if frame + 1 < request.max_frames {
            let next = models.frames(&group)?.add(&pad);
            (logits, hidden) = talker.step(models, &next)?;
        }
        display.frame_done();
    }
    display.warn("stopped at --max-frames before the speech ended");
    Ok(codes)
}

fn command() -> Command {
    let option = |name: &'static str, value: &'static str, help: &'static str| {
        Arg::new(name).long(name).value_name(value).help(help)
    };
    Command::new(SLUG)
        .about("Says a text in the voice of a reference recording (Qwen3-TTS 0.6B Base)")
        .after_help(
            "Examples:\n  onnxtore run qwen3-tts:0.6b:base:I4 --text \"Hello from ONNX.\"\n  \
             onnxtore run qwen3-tts:0.6b:base:I4 --ref-audio me.wav \\\n      \
             --ref-text \"What I say in me.wav.\" --text \"Hello from ONNX.\" --out hello.wav",
        )
        .arg(
            option("text", "TEXT", "What to say")
                .short('t')
                .required(true),
        )
        .arg(
            option(
                "ref-audio",
                "WAV",
                "A recording of the voice to use [default: a demo voice]",
            )
            .short('a')
            .requires("ref-text")
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option(
                "ref-text",
                "TEXT",
                "Exactly what --ref-audio says; required with it",
            )
            .short('r')
            .requires("ref-audio"),
        )
        .arg(
            option("out", "WAV", "Where to write the speech")
                .short('o')
                .default_value("out.wav")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option("language", "NAME", "Language of the text, such as english")
                .short('l')
                .default_value("auto"),
        )
        .arg(
            option(
                "max-frames",
                "N",
                "Longest speech, at 12.5 frames per second",
            )
            .default_value("2048")
            .value_parser(value_parser!(u32).range(1..)),
        )
        .arg(
            Arg::new("greedy")
                .long("greedy")
                .action(ArgAction::SetTrue)
                .help("Always take the likeliest code instead of sampling"),
        )
        .arg(
            option("seed", "N", "Seed of the sampling")
                .default_value("0")
                .value_parser(value_parser!(u64)),
        )
        .arg(
            option("temperature", "T", "Randomness of the sampling")
                .default_value("0.9")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            option(
                "top-k",
                "K",
                "Sample among the K likeliest codes; 0 for all",
            )
            .default_value("50")
            .value_parser(value_parser!(u32)),
        )
        .arg(
            option(
                "save-codes",
                "FILE",
                "Also write the codes, one frame per line",
            )
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option(
                "model-dir",
                "DIR",
                "Weights, configuration and tokenizer [default: beside this executable]",
            )
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option(
                "record",
                "FILE",
                "Write what the models compute, to compare another build with",
            )
            .conflicts_with("replay")
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option(
                "replay",
                "FILE",
                "Run again as recorded, and report where this build differs",
            )
            .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            option(
                "cpu-thread",
                "N",
                "Threads sharing the work on CPU [default: ONNXTORE_THREADS, \
                 or the machine's fastest cores]",
            )
            .value_parser(value_parser!(NonZeroUsize)),
        )
        .arg(
            option(
                "cpu-grain-size",
                "N",
                "Least work, in multiplications, for each part of an operation \
                 split between threads [default: as compiled]",
            )
            .value_parser(value_parser!(NonZeroU64)),
        )
        .arg(
            Arg::new("timings")
                .long("timings")
                .action(ArgAction::SetTrue)
                .help("Time every operation and write an HTML report here"),
        )
}

fn run(arguments: &ArgMatches, linked: &[linked::Model; 8]) -> Result<(), String> {
    // First, so as to be dropped, and write its report, after the runtime.
    let _timings = arguments
        .get_flag("timings")
        .then(|| timings::record(linked));
    // Before anything computes, which decides the threads.
    if let Some(&threads) = arguments.get_one::<NonZeroUsize>("cpu-thread") {
        pool::set_threads(threads)?;
    }
    if let Some(&grain) = arguments.get_one::<NonZeroU64>("cpu-grain-size") {
        pool::set_grain(grain);
    }
    let programs = Programs::read(linked)?;
    let text = |name| arguments.get_one::<String>(name).map_or("", String::as_str);
    let path = |name| arguments.get_one::<PathBuf>(name);
    let directory = match path("model-dir") {
        Some(directory) => directory.clone(),
        None => std::env::current_exe()
            .map_err(|e| e.to_string())?
            .parent()
            .ok_or("the executable has no directory")?
            .to_path_buf(),
    };
    // The folder holds several models' files, told apart by their prefix: the
    // name the linked models were compiled under, which says the quantization.
    let suffix = format!(".{}.safetensors", Model::SpeakerEncoder.name());
    let prefix = programs.weights[Model::SpeakerEncoder as usize]
        .iter()
        .find_map(|file| file.strip_suffix(&suffix))
        .ok_or("the speaker encoder's weights file has an unexpected name")?;
    let beside = |file: &str| directory.join(format!("{prefix}.{file}"));
    let config = Config::load(&beside("config.json"))?;
    let tokenizer = Tokenizer::load(
        &beside("vocab.json"),
        &beside("merges.txt"),
        &beside("tokenizer_config.json"),
    )?;
    let language = match text("language").to_lowercase().as_str() {
        "auto" => None,
        name => {
            let found = config.languages.iter().find(|(known, _)| known == name);
            let known: Vec<&str> = config.languages.iter().map(|(n, _)| n.as_str()).collect();
            let (_, id) = found.ok_or_else(|| {
                format!(
                    "unknown language {name:?}; use auto or: {}",
                    known.join(", ")
                )
            })?;
            Some(*id)
        }
    };
    // Given together, or both taken from beside the executable.
    let given = path("ref-audio").zip(arguments.get_one::<String>("ref-text"));
    let (recording, transcript) = match given {
        Some((recording, transcript)) => (recording.clone(), transcript.clone()),
        None => {
            let file = beside("reference.txt");
            let transcript = fs::read_to_string(&file).map_err(|e| {
                format!(
                    "no default voice ({}: {e}); run `onnxtore pull`, or pass --ref-audio and \
                     --ref-text",
                    file.display()
                )
            })?;
            (beside("reference.wav"), transcript.trim().to_string())
        }
    };
    let reference = audio::read(&recording, RATE)?;
    if reference.len() < RATE as usize / 2 {
        return Err("the reference recording is shorter than half a second".into());
    }

    let mut runtime = Runtime::default();
    for file in programs.weights.iter().flatten() {
        runtime.load_weights(&directory.join(file))?;
    }
    let request = Request {
        text: text("text"),
        reference_text: &transcript,
        language,
        max_frames: *arguments.get_one::<u32>("max-frames").unwrap_or(&2048) as usize,
    };
    let mut sampler = Sampler {
        random: (!arguments.get_flag("greedy"))
            .then(|| *arguments.get_one::<u64>("seed").unwrap_or(&0)),
        temperature: *arguments.get_one::<f64>("temperature").unwrap_or(&0.9),
        top_k: *arguments.get_one::<u32>("top-k").unwrap_or(&50) as usize,
    };

    // All the user chose that the values of a run depend on.
    let settings = format!(
        "text: {}\nreference text: {}\nlanguage: {:?}\nmax frames: {}\n\
         seed: {:?}\ntemperature: {}\ntop k: {}",
        request.text,
        request.reference_text,
        request.language,
        request.max_frames,
        sampler.random,
        sampler.temperature,
        sampler.top_k,
    );
    let mut record = match (path("record"), path("replay")) {
        (Some(file), _) => Record::write(file, settings),
        (_, Some(file)) => Record::replay(file, &settings)?,
        _ => Record::off(),
    };
    // The same recording of the voice, or nothing that follows compares.
    record.floats("reference recording", &reference)?;

    let voice = match given {
        Some(_) => recording.display().to_string(),
        None => "the demo voice".to_string(),
    };
    let display = Display::new(SLUG, request.text, &voice);
    let mut models = Models {
        runtime,
        programs,
        display: display.clone(),
    };
    let codes = generate(
        &mut models,
        &config,
        &tokenizer,
        &request,
        &mut sampler,
        &reference,
        &mut record,
    )?;
    if codes.is_empty() {
        return Err("the model ended the speech before saying anything".into());
    }
    if let Some(file) = path("save-codes") {
        let lines: String = codes
            .chunks(GROUPS)
            .map(|frame| {
                let numbers: Vec<String> = frame.iter().map(i64::to_string).collect();
                numbers.join(" ") + "\n"
            })
            .collect();
        fs::write(file, lines).map_err(|e| format!("{}: {e}", file.display()))?;
    }
    let frames = (codes.len() / GROUPS) as u64;
    display.stage(
        Stage::Decode,
        frames.div_ceil(DECODER_FRAMES as u64)
            * models.programs.operations[Model::TokDecoder as usize],
    );
    let wave = models.decode(&codes)?;
    record.floats("audio", &wave)?;
    let out = path("out").ok_or("no output file")?;
    audio::write(out, &wave, RATE)?;
    display.finish();
    let speech = wave.len() as f64 / f64::from(RATE);
    let took = display.elapsed().as_secs_f64();
    println!(
        "\n  {} wrote {}  {}",
        style("✓").green().bold(),
        style(out.display()).bold(),
        style(format!(
            "{speech:.2} s of speech in {took:.0} s, {:.3}× real time",
            // Speed: below 1 is slower than the speech itself.
            speech / took.max(0.001)
        ))
        .dim()
    );
    if let Some(said) = record.finish()? {
        println!("\n{said}");
    }
    Ok(())
}

/// Starts the program.
///
/// # Safety
///
/// `models` holds the eight models in the order of `Model::ALL`, as
/// [`linked::models`] reads them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn onnxtore_driver_qwen3_tts_0_6b_base(models: *const linked::Entry) {
    main(&unsafe { linked::models(models) })
}

fn main(linked: &[linked::Model; 8]) {
    let mut command = command();
    let arguments = command.get_matches_mut();
    if let Err(message) = run(&arguments, linked) {
        command.error(ErrorKind::Io, message).exit();
    }
}
