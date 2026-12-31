//! Things in pictures by their names. Each picture is read once and each name once, however many of the others there are.

use cozy_model_catalog::models::sam3::SegmentInput;
use serde::{Deserialize, Serialize};
use strassen::prelude::*;
use strassen::tokenizer::{EncodeOptions, Tokenizer};
use strassen_media::RoundingMode;
use strassen_media::resize::{resize_bilinear_planes_f32, resize_bilinear_rgb8};

use crate::config::{GRID, QUERIES, SIDE, Sam3Config, WIDTH, WINDOW, WORDS};
use crate::model::{self, Looks, Seen};
use crate::package::{MODEL, TOKENIZER, picture_id};
use crate::places::{self, Boxes};

/// Side of an outline as the network draws it, and how many it draws at once.
const OUTLINE: usize = 4 * GRID;
const AT_ONCE: usize = 8;

/// What was found, one entry of each list for each thing, the surest first within a picture and a name.
#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Found {
    /// White where the thing is, as large as its picture. None of them if the outlines weren't asked for.
    pub masks: Vec<Image>,
    /// The number of its picture, from 0, and of its name.
    pub image: Vec<i64>,
    pub what: Vec<i64>,
    /// How sure it is, from 0 to 1.
    pub scores: Vec<f64>,
    /// Left, top, right and bottom in pixels.
    pub boxes: Vec<Vec<f64>>,
}

fn wrong(why: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp { op: "sam3".into(), detail: why.to_string() }
}

/// What stays the same from picture to picture.
struct Kept<'r> {
    config: Sam3Config,
    /// Cosine and sine for the whole picture and for a window, then the place of each token.
    turns: Vec<Tensor<'r>>,
    places: Tensor<'r>,
    names: Vec<Tensor<'r>>,
    queries: Tensor<'r>,
    looks: Boxes,
}

/// A picture at 288 and at 144 places a side, and as the tokens that names are looked for in.
type Sizes<'r> = [Tensor<'r>; 3];

struct Thing {
    score: f32,
    corners: [f32; 4],
    /// [`OUTLINE`] numbers a side, above 0 where it is.
    outline: Option<Vec<f32>>,
}

#[entrypoint(package = "_/sam3")]
async fn segment(req: &mut Request<'_>, input: SegmentInput) -> AuthorResult<Found> {
    let kept = keep(req, &input.what).await?;
    let mut found = Found::default();
    req.stage("looking");
    for n in 0..input.images.len() {
        req.check_cancelled()?;
        let t = std::time::Instant::now();
        let staged = req.staged_image(&picture_id(n))?;
        let picture = req.open_image(&staged).await?;
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        let rgb = picture.to_rgb8()?;
        eprintln!("SAM3T open {:?}", t.elapsed());
        let sizes = see(req, &kept, &rgb, (width, height)).await?;
        req.sync_compute()?;
        eprintln!("SAM3T seen {:?}", t.elapsed());
        for (what, name) in kept.names.iter().enumerate() {
            for thing in look(req, &kept, &sizes, name, &input).await? {
                if let Some(outline) = &thing.outline {
                    let mask = resize_bilinear_planes_f32(outline, 1, OUTLINE, OUTLINE, height, width).map_err(wrong)?;
                    let mask = HostImage::from_rgb8(width as u32, height as u32, mask.iter().flat_map(|&at| [if at > 0.0 { 255 } else { 0 }; 3]).collect())?;
                    found.masks.push(req.image_from_host(mask, &ImageEncode::png()).await?);
                }
                found.image.push(n as i64);
                found.what.push(what as i64);
                found.scores.push(f64::from(thing.score));
                found.boxes.push(thing.corners.iter().zip([width, height, width, height]).map(|(at, side)| f64::from(*at) * side as f64).collect());
            }
        }
        req.progress(n + 1, input.images.len(), "looking");
    }
    Ok(found)
}

async fn keep<'r>(req: &mut Request<'r>, what: &[String]) -> Result<Kept<'r>> {
    let config: Sam3Config = req.config(MODEL)?;
    let tokenizer = req.host_resource::<Tokenizer>(TOKENIZER).ok_or_else(|| wrong("its tokenizer didn't come"))?;
    let mut turns = vec![];
    for (whole, side) in [(true, GRID), (false, WINDOW)] {
        for table in places::turns(whole) {
            turns.push(req.import(HostTensor::from_f32(&table, [side * side, 32])?).await?);
        }
    }
    let places = req.import(HostTensor::from_f32(&places::grid(), [1, GRID * GRID, WIDTH])?).await?;
    let mut names = vec![];
    for name in what {
        let options = EncodeOptions { max_length: Some(WORDS), add_bos: true, add_eos: true, truncate: true, ..EncodeOptions::raw() };
        let words: Vec<i32> = tokenizer.encode_with_options(name.trim(), options).input_ids.iter().map(|&id| id as i32).collect();
        let words = req.import(HostTensor::from_i32(&words, [1, words.len()])?).await?;
        names.push(req.compute(&words, |ops, words| model::name(ops, &config, words)).await?);
    }
    let first = req.compute_many(&(), |ops, ()| Ok(vec![model::queries(ops)?, model::first_boxes(ops)?])).await?;
    let [queries, looks] = <[_; 2]>::try_from(first).map_err(|_| wrong("the decoder has no beginning"))?;
    let looks = Boxes::first(&req.readback(&looks).await?.to_f32()?);
    Ok(Kept { config, turns, places, names, queries, looks })
}

/// The network reads a square, whatever the picture's shape.
async fn see<'r>(req: &mut Request<'r>, kept: &Kept<'r>, rgb: &[u8], (width, height): (usize, usize)) -> Result<Sizes<'r>> {
    let t = std::time::Instant::now();
    let square = resize_bilinear_rgb8(rgb, width, height, SIDE, SIDE, RoundingMode::TiesToEven).map_err(wrong)?;
    let planes: Vec<f32> = (0..3).flat_map(|channel| square[channel..].iter().step_by(3).map(|&value| f32::from(value) / 127.5 - 1.0)).collect();
    let rgb = req.import(HostTensor::from_f32(&planes, [1, 3, SIDE, SIDE])?.with_layout(Layout::Nchw)).await?;
    req.sync_compute()?;
    eprintln!("SAM3T resized+imported {:?}", t.elapsed());
    let mut inputs = vec![&rgb];
    inputs.extend(&kept.turns);
    let sizes = req.compute_many(&inputs, |ops, x| {
        let tokens = model::picture(ops, &kept.config, x[0], [x[1], x[2]], [x[3], x[4]])?;
        let [large, middle, small] = model::sizes(ops, tokens)?;
        let small = ops.permute(ops.reshape(small, [1, WIDTH, GRID * GRID])?, &[0, 2, 1])?;
        Ok(vec![large, middle, ops.cast(small, DType::F32)?])
    });
    <[_; 3]>::try_from(sizes.await?).map_err(|_| wrong("the picture has other sizes"))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Everything in a picture that a name fits, the surest first.
async fn look<'r>(req: &mut Request<'r>, kept: &Kept<'r>, [large, middle, tokens]: &Sizes<'r>, name: &Tensor<'r>, input: &SegmentInput) -> Result<Vec<Thing>> {
    let config = kept.config;
    let t = std::time::Instant::now();
    let read = req.compute_many(&(tokens, &kept.places, name), |ops, (tokens, places, name)| {
        let seen = Seen { tokens, places };
        let asked = model::asked(ops, &config, name, seen)?;
        Ok(vec![asked, model::minded(ops, &config, seen, asked)?])
    });
    let [asked, minded] = <[_; 2]>::try_from(read.await?).map_err(|_| wrong("the name wasn't read"))?;
    req.sync_compute()?;
    eprintln!("SAM3T minded {:?}", t.elapsed());
    let (mut x, mut boxes) = (None, kept.looks.clone());
    for layer in 0..config.decoder {
        let waves = req.import(HostTensor::from_f32(&boxes.waves(), [QUERIES, 2 * WIDTH])?).await?;
        let [across, down] = boxes.distances();
        let across = req.import(HostTensor::from_f32(&across, [QUERIES, GRID, 2])?).await?;
        let down = req.import(HostTensor::from_f32(&down, [QUERIES, GRID, 2])?).await?;
        let inputs = [x.as_ref().unwrap_or(&kept.queries), &waves, &across, &down, &minded, &kept.places, &asked].to_vec();
        let made = req.compute_many(&inputs, |ops, v| {
            let looks = Looks { waves: v[1], across: v[2], down: v[3] };
            Ok(model::step(ops, layer, v[0], looks, Seen { tokens: v[4], places: v[5] }, v[6])?.to_vec())
        });
        let [next, moved] = <[_; 2]>::try_from(made.await?).map_err(|_| wrong("a step of the decoder is missing"))?;
        boxes = boxes.moved(&req.readback(&moved).await?.to_f32()?);
        x = Some(next);
    }
    eprintln!("SAM3T decoded {:?}", t.elapsed());
    let x = x.ok_or_else(|| wrong("the decoder has no layers"))?;
    let ends = req.compute_many(&(&x, &asked), |ops, (x, asked)| Ok(model::found(ops, x, asked)?.to_vec())).await?;
    let [there, fits, hands] = &req.readback_many(&ends.iter().collect::<Vec<_>>()).await?[..] else { return Err(wrong("the decoder has no end")) };
    let (there, fits, hands) = (sigmoid(there.to_f32()?[0]), fits.to_f32()?, hands.to_f32()?);
    eprintln!("SAM3T scored {:?}", t.elapsed());
    let mut sure: Vec<(usize, f32)> = fits.iter().map(|&fit| there * sigmoid(fit)).enumerate().filter(|(_, score)| *score > input.threshold as f32).collect();
    sure.sort_by(|a, b| b.1.total_cmp(&a.1));
    sure.truncate(input.most as usize);
    let thing = |(n, score): &(usize, f32), outline| Thing { score: *score, corners: boxes.corners(*n), outline };
    if !input.outlines {
        return Ok(sure.iter().map(|one| thing(one, None)).collect());
    }
    let mut things = vec![];
    for some in sure.chunks(AT_ONCE) {
        // Always as many, so that the card's work is planned once.
        let mut rows: Vec<f32> = some.iter().flat_map(|(n, _)| &hands[n * WIDTH..(n + 1) * WIDTH]).copied().collect();
        rows.resize(AT_ONCE * WIDTH, 0.0);
        let rows = req.import(HostTensor::from_f32(&rows, [1, AT_ONCE, WIDTH])?).await?;
        let drawn = req.compute(&(&minded, &asked, large, middle, &rows), |ops, (minded, asked, large, middle, rows)| model::outlines(ops, minded, asked, [large, middle], rows)).await?;
        let drawn = req.readback(&drawn).await?.to_f32()?;
        things.extend(some.iter().zip(drawn.chunks_exact(OUTLINE * OUTLINE)).map(|(one, outline)| thing(one, Some(outline.to_vec()))));
    }
    eprintln!("SAM3T drawn {:?}", t.elapsed());
    Ok(things)
}
