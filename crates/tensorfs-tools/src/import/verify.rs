//! A planned import checked against its family ([`crate::family`]) before its bulk lands: each
//! base component's keys and shapes against the family's forms, the tensors a converter permutes
//! by the layout probe, and each LoRA component's targets against the base component it fits.
//!
//! A source a family's converter table wrote is refused when it matches no form or its probe
//! fails; that is a wrong conversion. A source in its own Diffusers layout whose class names a
//! family only gets no `family` then: it is some other model of that class.

use std::collections::BTreeMap;

use crate::err::{refuse, Code, Result};
use crate::family::{self, probe, Adapter, Family, Record, Stored, TrainedOnRecord};
use crate::format::{decode, Config, Dtype, PartBytes};

use super::engine::{Planned, Reading, Recognized, Table};
use super::source::{Group, SourceSet};
use super::Layout;

/// What the check found: the base's family, each LoRA component's adapter, and what it said.
#[derive(Debug, Default)]
pub(crate) struct Checked {
    pub family: Option<Record>,
    pub adapters: BTreeMap<String, Adapter>,
    /// One line per finding (the form, each probed component's variant and cosine, why none).
    pub notes: Vec<String>,
}

/// Whether a component is a LoRA's: every tensor a factor, an alpha or one it keeps, or in a whole module its adapter
/// config carries.
fn is_lora(tensors: &[&Planned], config: Option<&Config>) -> bool {
    let carried = |key: &str| config.is_some_and(|config| super::lora::saved(key, config));
    !tensors.is_empty() && tensors.iter().all(|p| family::lora_key(&p.key) || carried(&p.key))
}

pub(crate) struct Input<'a> {
    pub set: &'a SourceSet,
    pub tables: &'a [Table],
    pub recognized: &'a Recognized,
    pub planned: &'a mut [Planned],
    pub layout: &'a Layout,
    /// Each output component's source group.
    pub sources: &'a BTreeMap<String, &'a Group>,
    /// A GGUF is converted by its own names table: no family is verified.
    pub gguf: bool,
    /// `--trained-on`: the component a LoRA was trained on, as its uploader says.
    pub trained_on: Option<&'a str>,
    /// The pinned sources: a family variant's own reference names the variant a component is.
    pub pinned: &'a [String],
}

pub(crate) fn check(input: &mut Input) -> Result<Checked> {
    let mut by: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, p) in input.planned.iter().enumerate() {
        by.entry(p.component.clone()).or_default().push(i);
    }
    let config = |c: &str| input.layout.components.iter().find(|f| f.name == c).map(|f| &f.config);
    let mut loras: Vec<(String, Vec<usize>)> = Vec::new();
    let mut bases: Vec<(String, Vec<usize>)> = Vec::new();
    for (c, idxs) in by {
        let tensors: Vec<&Planned> = idxs.iter().map(|&i| &input.planned[i]).collect();
        if is_lora(&tensors, config(&c)) {
            loras.push((c, idxs));
        } else {
            bases.push((c, idxs));
        }
    }
    let mut out = Checked::default();
    if !input.gguf && !bases.is_empty() {
        base(input, &bases, &mut out)?;
    }
    for (component, idxs) in &loras {
        let tensors: Vec<&Planned> = idxs.iter().map(|&i| &input.planned[i]).collect();
        if let Some(adapter) = lora(input, component, &tensors, &mut out.notes)? {
            out.adapters.insert(component.clone(), adapter);
        }
    }
    if let Some(asked) = input.trained_on.filter(|_| out.adapters.is_empty()) {
        return refuse(
            Code::UNKNOWN_FIELD,
            format!("--trained-on {asked} names what a LoRA was trained on; this source has no LoRA of a known family"),
        );
    }
    Ok(out)
}

fn table_names<'a>(input: &Input<'a>, lora: bool) -> Vec<&'a str> {
    (input.recognized.tables.iter())
        .map(|t| &input.tables[*t])
        .filter(|t| t.lora.is_some() == lora)
        .map(|t| t.name.as_str())
        .collect()
}

fn base(input: &mut Input, bases: &[(String, Vec<usize>)], out: &mut Checked) -> Result<()> {
    let tables = table_names(input, false);
    let by_table = tables.iter().find_map(|t| family::of_table(t));
    let classes = (input.layout.pipeline.iter().map(|p| p.class.name.as_str()))
        .chain(input.layout.components.iter().map(|c| c.class.name.as_str()));
    let planned = &*input.planned;
    let form = |fam: &Family| {
        let stored: Vec<Stored> = (bases.iter().filter(|(c, _)| fam.def(c).is_some()))
            .map(|(c, idxs)| Stored {
                name: c.as_str(),
                keys: idxs.iter().map(|&i| (planned[i].key.as_str(), planned[i].shape.as_slice())).collect(),
            })
            .collect();
        !stored.is_empty() && fam.form_of(&stored).is_ok()
    };
    // A class several families share (Qwen3-VL's) is the first's whose form its components are. A part alone (a VAE) is the one
    // family's whose component it is a form of; a part several share is none of theirs alone.
    let named = match by_table {
        Some(fam) => vec![fam],
        None => match family::of_classes(classes) {
            named if !named.is_empty() => named,
            _ => {
                let parts = input.layout.components.iter().map(|c| (c.name.as_str(), c.class.name.as_str()));
                let fits: Vec<&Family> = family::of_parts(parts).into_iter().filter(|fam| form(fam)).collect();
                if fits.len() != 1 {
                    return Ok(());
                }
                fits
            }
        },
    };
    let Some(fam) = named.iter().copied().find(|fam| form(fam)).or(named.first().copied()) else {
        return Ok(());
    };
    let converted = by_table.is_some();
    let wrong = |code, why: String| match converted {
        true => refuse(code, format!(
            "{} converts it, but {why}. Name the format its producer writes (--source-format <format>), or keep \
             it unconverted (--source-format {})",
            tables.join(", "),
            super::AS_IS
        )),
        false => Ok(Some(format!("no family: {why}"))),
    };
    // Its components are verified; another component (an extra model in the repo) is not a wrong
    // conversion of the family, but the checkpoint then is not the family's alone.
    let (mine, foreign): (Vec<_>, Vec<_>) = bases.iter().partition(|(c, _)| fam.def(c).is_some());
    if mine.is_empty() {
        return Ok(());
    }
    let stored: Vec<Stored> = (mine.iter())
        .map(|(c, idxs)| Stored {
            name: c.as_str(),
            keys: idxs.iter().map(|&i| (planned[i].key.as_str(), planned[i].shape.as_slice())).collect(),
        })
        .collect();
    let form = match fam.form_of(&stored) {
        Ok(form) => form,
        Err(why) => {
            out.notes.extend(wrong(Code::FAMILY_MISMATCH, format!("it is no {} form: {why}", fam.name))?);
            return Ok(());
        }
    };
    let mut components = BTreeMap::new();
    let mut rewritten: Vec<(usize, Planned)> = Vec::new();
    for (name, idxs) in &mine {
        let tensors: Vec<&Planned> = idxs.iter().map(|&i| &planned[i]).collect();
        match probe_component(input.set, fam, name, &tensors)? {
            Probed::Unprobed => {
                let pinned: Vec<&str> = input.pinned.iter().map(String::as_str).collect();
                components.insert(name.clone(), fam.pinned_variant(name, &pinned).to_owned());
            }
            Probed::Matched { variant, notes, resolved } => {
                out.notes.extend(notes);
                components.insert(name.clone(), variant);
                for (pos, replacement) in resolved {
                    rewritten.push((idxs[pos], replacement));
                }
            }
            Probed::Unread(why) => {
                out.notes.push(format!("no family: {why}"));
                return Ok(());
            }
            Probed::Mismatch(why) => {
                out.notes.extend(wrong(Code::LAYOUT_MISMATCH, why)?);
                return Ok(());
            }
        }
    }
    for (idx, replacement) in rewritten {
        input.planned[idx] = replacement;
    }
    if !foreign.is_empty() {
        let names: Vec<&str> = foreign.iter().map(|(c, _)| c.as_str()).collect();
        out.notes.push(format!("no family: {} {} not {}'s", names.join(", "), if names.len() == 1 { "is" } else { "are" }, fam.name));
        return Ok(());
    }
    out.notes.insert(0, format!("{} {form}", fam.name));
    out.family = Some(Record { name: fam.name.clone(), form, reference: fam.reference.clone(), components });
    Ok(())
}

#[derive(Debug)]
enum Probed {
    /// The family probes none of the component's tensors.
    Unprobed,
    Matched {
        variant: String,
        notes: Vec<String>,
        /// Positions in `tensors` whose planned reading was resolved against the layout probe
        /// (e.g. a square `[n, n]` tensor already stored in canonical orientation, skipping its
        /// `permute: [1, 0]`).
        resolved: Vec<(usize, Planned)>,
    },
    /// Its probed tensors could not be read (an encoding this build cannot decode).
    Unread(String),
    Mismatch(String),
}

fn tensor_sketches(
    set: &SourceSet,
    probe: &probe::Probe,
    p: &Planned,
    blocks: &[u64],
) -> Result<Option<Vec<Vec<f64>>>> {
    let cols: u64 = p.shape[1..].iter().product();
    let mut sketches = Vec::with_capacity(blocks.len());
    for &b in blocks {
        let Some(rows) = block(set, p, b * probe.rows, probe.rows)? else {
            return Ok(None);
        };
        sketches.push(probe.sketch(&rows, cols as usize));
    }
    Ok(Some(sketches))
}

/// Which variant of its family component `name`'s probed tensors match, by the worst block of
/// each against each variant's reference sketches.
fn probe_component(set: &SourceSet, fam: &Family, name: &str, tensors: &[&Planned]) -> Result<Probed> {
    let (Some(probe), Some((root, _))) = (&fam.probe, fam.def(name)) else { return Ok(Probed::Unprobed) };
    let variants = fam.variants(name);
    // Every probed row range at once, read ahead in parallel.
    let mut ranges = Vec::new();
    for t in probe.of(root) {
        let Some(p) = tensors.iter().find(|p| p.key == t.key) else { continue };
        for b in &t.blocks {
            ranges.extend(block_ranges(p, b * probe.rows, probe.rows));
        }
    }
    set.read_ranges(&ranges)?;
    // Each variant's worst block over every probed tensor (cosine, key, block), and its mean
    // distance over them.
    let mut seen: BTreeMap<String, ((f64, String, u64), f64)> = BTreeMap::new();
    let mut notes: Vec<String> = Vec::new();
    let mut resolved: Vec<(usize, Planned)> = Vec::new();
    let mut probed = 0;
    for t in probe.of(root) {
        let Some((pos, &p)) = tensors.iter().enumerate().find(|(_, p)| p.key == t.key) else { continue };
        let Some(sketches) = tensor_sketches(set, probe, p, &t.blocks)? else {
            return Ok(Probed::Unread(format!("{name}/{}: a {} tensor this build cannot read", p.key, scheme(p))));
        };
        let mut matched: Vec<probe::Agreement> =
            probe::agreements(probe, t, &sketches).into_iter().filter(|a| variants.contains(&a.variant.as_str())).collect();
        let best_planned = matched.iter().map(|a| a.worst).fold(f64::NEG_INFINITY, f64::max);
        // A converter's `permute: [1, 0]` on a square `[n, n]` tensor (such as SDXL single-file
        // `text_projection`) cannot be told from an already-canonical `[out, in]` export by shape
        // alone. When the transposed orientation fails the probe, check the un-transposed
        // orientation against the same reference sketches and adopt it only if it passes.
        if !matched.is_empty() && best_planned < probe.min_cosine {
            if let Some(alt) = p.untransposed() {
                let mut alt_ranges = Vec::new();
                for b in &t.blocks {
                    alt_ranges.extend(block_ranges(&alt, b * probe.rows, probe.rows));
                }
                set.read_ranges(&alt_ranges)?;
                if let Some(alt_sketches) = tensor_sketches(set, probe, &alt, &t.blocks)? {
                    let alt_matched: Vec<probe::Agreement> = probe::agreements(probe, t, &alt_sketches)
                        .into_iter()
                        .filter(|a| variants.contains(&a.variant.as_str()))
                        .collect();
                    let best_alt = alt_matched.iter().map(|a| a.worst).fold(f64::NEG_INFINITY, f64::max);
                    if best_alt >= probe.min_cosine {
                        notes.push(format!(
                            "{name}/{}: already in canonical orientation (layout probe cosine {best_alt:.3} un-transposed vs \
                             {best_planned:.3} transposed); skipping transpose",
                            p.key
                        ));
                        resolved.push((pos, alt));
                        matched = alt_matched;
                    }
                }
            }
        }
        probed += 1;
        for a in matched {
            let entry = seen.entry(a.variant.clone()).or_insert(((f64::INFINITY, String::new(), 0), 0.0));
            if a.worst < entry.0 .0 {
                entry.0 = (a.worst, t.key.clone(), a.worst_block);
            }
            entry.1 += a.distance;
        }
    }
    for entry in seen.values_mut() {
        entry.1 /= probed.max(1) as f64;
    }
    let Some((_, ((cosine, key, block), _))) = seen.iter().max_by(|a, b| a.1 .0 .0.total_cmp(&b.1 .0 .0)) else {
        return Ok(Probed::Unprobed);
    };
    if *cosine < probe.min_cosine {
        return Ok(Probed::Mismatch(format!(
            "{name}/{key} block {block} is not where {}'s reference holds its rows (layout probe cosine {cosine:.3}; \
             a fine-tune of it reads at least {}): the converter's layout is not this file's",
            fam.name, probe.min_cosine
        )));
    }
    // The variant it is: the nearest by mean distance, when distinctly nearer than every other.
    let (nearest, near) = seen.iter().min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).map(|(v, s)| (v, s.1)).expect("one seen");
    let distinct = seen.iter().all(|(v, s)| v == nearest || s.1 >= near * probe.distinct);
    let variant = if distinct { nearest.clone() } else { name.to_owned() };
    let shown: Vec<String> = seen.iter().map(|(v, s)| format!("{v} worst {:.4} mean distance {:.1e}", s.0 .0, s.1)).collect();
    let line = format!(
        "{name} is {} by its layout probe ({})",
        if distinct { variant.as_str() } else { "no one variant" },
        shown.join("; ")
    );
    notes.insert(0, line);
    Ok(Probed::Matched { variant, notes, resolved })
}

fn scheme(p: &Planned) -> String {
    p.encoding.as_ref().map_or_else(|| p.dtype.to_string(), |e| e.scheme.clone())
}

/// `count` rows of `p` from row `first`, as f64 (`count × cols`); none for a tensor this build
/// cannot decode. A plain tensor reads only those rows; an encoded one is read whole and decoded.
fn block(set: &SourceSet, p: &Planned, first: u64, count: u64) -> Result<Option<Vec<f64>>> {
    let cols: u64 = p.shape[1..].iter().product();
    let Some(encoding) = &p.encoding else {
        let read = &p.parts[0].read;
        let Some(bits) = read.source.bits().filter(|b| b.is_multiple_of(8)) else { return Ok(None) };
        let bytes = match read.inline.is_some() || read.derive.is_some() {
            true => {
                let whole = whole(set, read)?;
                let row = (cols * bits / 8) as usize;
                whole[first as usize * row..(first + count) as usize * row].to_vec()
            }
            false => rows(set, read, bits / 8, cols, first, count)?,
        };
        return Ok(values(&read.source, &bytes));
    };
    let parts: Vec<(String, Vec<u8>)> =
        (p.parts.iter()).map(|part| Ok((part.role.clone(), whole(set, &part.read)?))).collect::<Result<_>>()?;
    let map: BTreeMap<&str, PartBytes> = (p.parts.iter().zip(&parts))
        .map(|(part, (role, bytes))| (role.as_str(), PartBytes { dtype: &part.dtype, shape: &part.shape, bytes }))
        .collect();
    let Ok(decoded) = decode(&p.dtype, &p.shape, encoding, &map) else { return Ok(None) };
    let Some(bits) = p.dtype.bits() else { return Ok(None) };
    let row = (cols * bits / 8) as usize;
    Ok(values(&p.dtype, &decoded[first as usize * row..(first + count) as usize * row]))
}

/// Runs shorter than this (e.g. a transposed 2D weight's 2-byte runs) are fetched as one
/// contiguous source tensor span and gathered in memory, matching `TensorReader`.
const SHORT_RUN: u64 = 4096;

fn is_short_run(read: &Reading) -> bool {
    read.runs.count() > 1 && read.runs.run * read.unit < SHORT_RUN
}

/// The ranges [`block`] reads of `p`: `(file, start, len)`.
fn block_ranges(p: &Planned, first: u64, count: u64) -> Vec<(usize, u64, u64)> {
    let cols: u64 = p.shape[1..].iter().product();
    let whole = |r: &Reading| match (r.inline.is_some(), &r.derive) {
        (true, _) => vec![],
        (false, Some(d)) => std::iter::once((r.start, r.len)).chain(d.with.iter().copied()).collect(),
        (false, None) if is_short_run(r) => vec![(r.start, r.len)],
        (false, None) => ranges(r, r.unit, 1, 0, r.runs.count() * r.runs.run),
    };
    let plain = |r: &Reading| match (r.inline.is_some() || r.derive.is_some(), r.source.bits()) {
        (false, Some(bits)) if bits.is_multiple_of(8) && is_short_run(r) => vec![(r.start, r.len)],
        (false, Some(bits)) if bits.is_multiple_of(8) => ranges(r, bits / 8, cols, first, count),
        _ => vec![],
    };
    let out: Vec<(u64, u64, usize)> = match &p.encoding {
        None => plain(&p.parts[0].read).into_iter().map(|(s, l)| (s, l, p.parts[0].read.file)).collect(),
        Some(_) => (p.parts.iter()).flat_map(|part| whole(&part.read).into_iter().map(|(s, l)| (s, l, part.read.file))).collect(),
    };
    out.into_iter().map(|(s, l, f)| (f, s, l)).collect()
}

/// The byte ranges of output rows `first..first + count` of a plain reading (`elem` bytes per
/// element, `cols` per row), through its runs; adjacent ones joined.
fn ranges(read: &Reading, elem: u64, cols: u64, first: u64, count: u64) -> Vec<(u64, u64)> {
    let per = elem / read.unit;
    let (from, to) = (first * cols * per, (first + count) * cols * per);
    let run = read.runs.run;
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut at = from;
    while at < to {
        let k = at / run;
        let end = to.min((k + 1) * run);
        let start = read.start + (read.runs.offset(k) + at - k * run) * read.unit;
        let len = (end - at) * read.unit;
        match ranges.last_mut() {
            Some(last) if last.0 + last.1 == start => last.1 += len,
            _ => ranges.push((start, len)),
        }
        at = end;
    }
    ranges
}

/// The source bytes of output rows `first..first + count` of a plain reading.
fn rows(set: &SourceSet, read: &Reading, elem: u64, cols: u64, first: u64, count: u64) -> Result<Vec<u8>> {
    if is_short_run(read) {
        let buf = set.read_at(read.file, read.start, read.len)?;
        return gather(read, &buf, elem, cols, first, count);
    }
    let mut out = Vec::new();
    for (start, len) in ranges(read, elem, cols, first, count) {
        out.extend(set.read_at(read.file, start, len)?);
    }
    Ok(out)
}

/// Gathers output rows `first..first + count` from a whole source tensor buffer `buf`
/// (`read.start..read.start + read.len`).
fn gather(read: &Reading, buf: &[u8], elem: u64, cols: u64, first: u64, count: u64) -> Result<Vec<u8>> {
    let per = elem / read.unit;
    let (from, to) = (first * cols * per, (first + count) * cols * per);
    let run = read.runs.run;
    let mut out = Vec::with_capacity(((to - from) * read.unit) as usize);
    let mut at = from;
    while at < to {
        let k = at / run;
        let end = to.min((k + 1) * run);
        let start = ((read.runs.offset(k) + at - k * run) * read.unit) as usize;
        let len = ((end - at) * read.unit) as usize;
        let Some(slice) = buf.get(start..start + len) else {
            return refuse(
                Code::CARRIER_TRUNCATED,
                format!("source tensor buffer ({} bytes) is shorter than {start}+{len}", buf.len()),
            );
        };
        out.extend_from_slice(slice);
        at = end;
    }
    Ok(out)
}

/// A reading's whole bytes: inline, computed from its ranges, or through its runs.
fn whole(set: &SourceSet, read: &Reading) -> Result<Vec<u8>> {
    if let Some(bytes) = &read.inline {
        return Ok(bytes.clone());
    }
    if let Some(d) = &read.derive {
        let sources = (std::iter::once((read.start, read.len)).chain(d.with.iter().copied()))
            .map(|(start, len)| set.read_at(read.file, start, len))
            .collect::<Result<Vec<_>>>()?;
        return Ok((d.f)(&sources.iter().map(Vec::as_slice).collect::<Vec<_>>()));
    }
    let units = read.runs.count() * read.runs.run;
    rows(set, read, read.unit, 1, 0, units)
}

/// Little-endian elements of `dtype` as f64; none for a dtype the probe does not read.
fn values(dtype: &Dtype, bytes: &[u8]) -> Option<Vec<f64>> {
    use crate::format::decode::elem;
    Some(match dtype {
        Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b) as f64).collect(),
        Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|&b| elem::bf16(u16::from_le_bytes(b)) as f64).collect(),
        Dtype::F16 => bytes.as_chunks::<2>().0.iter().map(|&b| elem::f16(u16::from_le_bytes(b)) as f64).collect(),
        Dtype::F8_E4M3 => bytes.iter().map(|b| elem::e4m3(*b) as f64).collect(),
        Dtype::F8_E5M2 => bytes.iter().map(|b| elem::e5m2(*b) as f64).collect(),
        Dtype::I8 => bytes.iter().map(|b| *b as i8 as f64).collect(),
        _ => return None,
    })
}

/// The adapter a LoRA component is: the family and base component its factors fit, by its
/// converter table's family or, for a PEFT adapter, by the one family component every target
/// fits; and what it was trained on, when declared.
fn lora(input: &Input, component: &str, tensors: &[&Planned], notes: &mut Vec<String>) -> Result<Option<Adapter>> {
    let targets = family::targets_of(tensors.iter().map(|p| (p.key.as_str(), p.shape.as_slice())));
    let claimed = (input.recognized.claims.iter())
        .find(|c| c.name == component && input.tables[c.table].lora.is_some())
        .and_then(|c| family::of_table(&input.tables[c.table].name));
    let (fam, base) = match claimed {
        Some(fam) => {
            let Some((root, _)) = fam.def(component) else { return Ok(None) };
            // A layer the family lacks is left to the run's composition, which skips it and says so.
            let unfit: Vec<&str> = targets.iter().filter(|(path, t)| !fam.takes(root, path, t)).map(|(path, _)| *path).collect();
            if unfit.len() == targets.len() {
                return refuse(
                    Code::ADAPTER_TARGET_UNSUPPORTED,
                    format!("{component}: {} {root} has none of its layers, or its factors fit none", fam.name),
                );
            }
            if !unfit.is_empty() {
                notes.push(format!(
                    "{component}: {} of {} layers fit no layer of {} {root}, and do not apply: {}",
                    unfit.len(), targets.len(), fam.name, unfit[..unfit.len().min(3)].join(", ")
                ));
            }
            (fam, root.to_owned())
        }
        None => match family::fitting(&targets).as_slice() {
            [(fam, base)] => (*fam, base.to_string()),
            _ => return Ok(None),
        },
    };
    let trained_on = match input.trained_on {
        Some(asked) => {
            let variants = fam.variants(&base);
            if !variants.contains(&asked) {
                return refuse(
                    Code::UNKNOWN_FIELD,
                    format!("--trained-on {asked}: a {} {base} LoRA trains one of {}", fam.name, variants.join(", ")),
                );
            }
            Some(TrainedOnRecord { component: asked.to_owned(), from: "--trained-on".into() })
        }
        None => (input.sources.get(component))
            .and_then(|g| fam.trained_on(&g.metadata))
            .map(|(component, from)| TrainedOnRecord { component, from }),
    };
    Ok(Some(Adapter { family: fam.name.clone(), component: base, trained_on }))
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use base64::Engine as _;

    use super::*;
    use crate::family::Def;
    use crate::import::engine::{f32_to_f16, layout as plan_layout, Ops, PlannedPart, TensorReader};
    use crate::import::remote::{At, Member, Provider};

    fn synthetic_matrix(seed: u64, count: usize) -> Vec<f64> {
        (0..count as u64)
            .map(|i| {
                let h = probe::splitmix64(seed.wrapping_add(i));
                // Quantized to 1/256 so every value is exact in F16.
                ((h >> 55) as i64 - 256) as f64 / 256.0
            })
            .collect()
    }

    fn transpose_sq(mat: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                out[r * n + c] = mat[c * n + r];
            }
        }
        out
    }

    fn to_f16_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_f16((v as f32).to_bits()).to_le_bytes())
            .collect()
    }

    fn to_f32_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect()
    }

    fn encode_sketches(probe: &probe::Probe, mat: &[f64], cols: usize, blocks: &[u64]) -> String {
        let mut bytes = Vec::new();
        for &b in blocks {
            let start = (b * probe.rows) as usize * cols;
            let end = start + probe.rows as usize * cols;
            let sk = probe.sketch(&mat[start..end], cols);
            for v in sk {
                bytes.extend_from_slice(&f32_to_f16((v as f32).to_bits()).to_le_bytes());
            }
        }
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    fn make_family(key: &str, shape: Vec<u64>, ref_mat: &[f64], blocks: Vec<u64>, min_cosine: f64) -> Family {
        let mut probe = probe::Probe {
            seed: 137,
            rows: 128,
            dims: 32,
            min_cosine,
            distinct: 3.0,
            tensors: vec![],
        };
        let sketch = encode_sketches(&probe, ref_mat, shape[1] as usize, &blocks);
        probe.tensors.push(probe::Tensor {
            component: "text_encoder_2".into(),
            key: key.into(),
            blocks,
            sketch: BTreeMap::from([("text_encoder_2".into(), sketch)]),
        });
        Family {
            name: "sdxl-fixture".into(),
            reference: "hf://example/sdxl@0000000000000000000000000000000000000000".into(),
            sources: vec![],
            classes: vec![],
            components: BTreeMap::from([(
                "text_encoder_2".into(),
                Def {
                    same_as: None,
                    class: None,
                    keys: vec![(key.into(), shape)],
                    optional: vec![],
                    sites: vec![],
                    reference: None,
                },
            )]),
            forms: BTreeMap::new(),
            probe: Some(probe),
            trained_on: vec![],
        }
    }

    fn write_source_set(bytes: &[u8]) -> (tempfile::NamedTempFile, SourceSet) {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(bytes).unwrap();
        let mut set = SourceSet::default();
        set.files.push(tmp.path().to_path_buf());
        set.remote.push(None);
        (tmp, set)
    }

    fn make_planned(
        key: &str,
        shape: &[u64],
        source: Dtype,
        cast: Option<Dtype>,
        ops: &Ops,
        start: u64,
        len: u64,
    ) -> Planned {
        let (out_shape, runs) = plan_layout(key, shape, ops).unwrap();
        let unit = source.bits().unwrap() / 8;
        let out_dtype = cast.clone().unwrap_or_else(|| source.clone());
        let read = Reading {
            file: 0,
            start,
            len,
            unit,
            runs,
            source,
            cast,
            inline: None,
            derive: None,
        };
        Planned {
            component: "text_encoder_2".into(),
            key: key.into(),
            dtype: out_dtype.clone(),
            shape: out_shape.clone(),
            encoding: None,
            parts: vec![PlannedPart {
                role: String::new(),
                dtype: out_dtype,
                shape: out_shape,
                read,
            }],
        }
    }

    #[test]
    fn probe_component_accepts_heavy_finetune_and_rejects_wrong_layout() {
        let sdxl_min_cosine = family::named("sdxl").unwrap().probe.as_ref().unwrap().min_cosine;
        assert!((sdxl_min_cosine - 0.7).abs() < 1e-12);

        let key = "text_model.encoder.layers.0.self_attn.k_proj.weight";
        let (rows, cols) = (256usize, 64usize);
        let w = synthetic_matrix(1000, rows * cols);
        let noise = synthetic_matrix(500_000, rows * cols);
        let fam = make_family(key, vec![rows as u64, cols as u64], &w, vec![0, 1], sdxl_min_cosine);

        // Heavy CLIP-G fine-tune (alpha=0.68 -> worst block cosine ~0.77, below 0.90 but above 0.70).
        let finetune: Vec<f64> = w.iter().zip(&noise).map(|(a, b)| a + 0.68 * b).collect();
        let ft_bytes = to_f16_bytes(&finetune);
        let (_tmp, set) = write_source_set(&ft_bytes);
        let p = make_planned(key, &[rows as u64, cols as u64], Dtype::F16, None, &Ops::default(), 0, ft_bytes.len() as u64);
        match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
            Probed::Matched { variant, resolved, .. } => {
                assert_eq!(variant, "text_encoder_2");
                assert!(resolved.is_empty());
            }
            other => panic!("expected heavy fine-tune to pass probe, got {other:?}"),
        }

        // Severely drifted weights (~0.30-0.42), swapped row blocks (~-0.19), and independent weights (~-0.14) all fail.
        let drifted: Vec<f64> = w.iter().zip(&noise).map(|(a, b)| a + 2.0 * b).collect();
        let swapped: Vec<f64> = w[128 * cols..].iter().chain(&w[..128 * cols]).copied().collect();
        for (label, bad) in [("drifted", drifted), ("swapped", swapped), ("independent", noise)] {
            let bad_bytes = to_f16_bytes(&bad);
            let (_tmp, set) = write_source_set(&bad_bytes);
            let p = make_planned(key, &[rows as u64, cols as u64], Dtype::F16, None, &Ops::default(), 0, bad_bytes.len() as u64);
            match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
                Probed::Mismatch(_) => {}
                other => panic!("{label} must fail layout probe, got {other:?}"),
            }
        }
    }

    #[test]
    fn probe_resolves_untransposed_square_text_projection_and_refuses_garbage() {
        let sdxl_min_cosine = family::named("sdxl").unwrap().probe.as_ref().unwrap().min_cosine;
        let key = "text_projection.weight";
        let n = 256usize;
        let canonical = synthetic_matrix(2000, n * n);
        let openclip_transposed = transpose_sq(&canonical, n);
        let garbage = synthetic_matrix(900_000, n * n);
        let fam = make_family(key, vec![n as u64, n as u64], &canonical, vec![0, 1], sdxl_min_cosine);
        let transpose_ops = Ops { permute: Some(vec![1, 0]), ..Ops::default() };
        let canonical_f16 = to_f16_bytes(&canonical);

        // Case 1: OpenCLIP single-file stores W^T; planned permute: [1, 0] matches directly and stays transposed.
        let src_t = to_f16_bytes(&openclip_transposed);
        let (tmp, set) = write_source_set(&src_t);
        let p = make_planned(key, &[n as u64, n as u64], Dtype::F16, None, &transpose_ops, 0, src_t.len() as u64);
        match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
            Probed::Matched { variant, resolved, .. } => {
                assert_eq!(variant, "text_encoder_2");
                assert!(resolved.is_empty(), "OpenCLIP-transposed tensor must keep permute: [1, 0]");
            }
            other => panic!("expected OpenCLIP-transposed text_projection to match, got {other:?}"),
        }
        let mut streamed = Vec::new();
        let f = File::open(tmp.path()).unwrap();
        TensorReader::new(&f, &p.parts[0].read, key.into()).unwrap().read_to_end(&mut streamed).unwrap();
        assert_eq!(streamed, canonical_f16);

        // Case 2a: HF/Diffusers re-saved single-file stores W already in [out, in] F16; probe detects canonical
        // orientation and rewrites Planned to skip transpose.
        let (tmp, set) = write_source_set(&canonical_f16);
        let p = make_planned(key, &[n as u64, n as u64], Dtype::F16, None, &transpose_ops, 0, canonical_f16.len() as u64);
        let rewritten = match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
            Probed::Matched { variant, notes, mut resolved } => {
                assert_eq!(variant, "text_encoder_2");
                assert!(notes.iter().any(|l| l.contains("skipping transpose")), "notes: {notes:?}");
                assert_eq!(resolved.len(), 1);
                let (pos, alt) = resolved.pop().unwrap();
                assert_eq!(pos, 0);
                alt
            }
            other => panic!("expected un-transposed F16 text_projection to resolve, got {other:?}"),
        };
        assert!(!rewritten.is_square_transpose());
        let mut streamed = Vec::new();
        let f = File::open(tmp.path()).unwrap();
        TensorReader::new(&f, &rewritten.parts[0].read, key.into()).unwrap().read_to_end(&mut streamed).unwrap();
        assert_eq!(streamed, canonical_f16);

        // Case 2b: Same un-transposed W stored as F32 with sdxl.single_file's cast: F16.
        let canonical_f32 = to_f32_bytes(&canonical);
        let (tmp, set) = write_source_set(&canonical_f32);
        let p = make_planned(
            key,
            &[n as u64, n as u64],
            Dtype::F32,
            Some(Dtype::F16),
            &transpose_ops,
            0,
            canonical_f32.len() as u64,
        );
        let rewritten = match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
            Probed::Matched { mut resolved, .. } => {
                assert_eq!(resolved.len(), 1);
                resolved.pop().unwrap().1
            }
            other => panic!("expected un-transposed F32->F16 text_projection to resolve, got {other:?}"),
        };
        assert_eq!(rewritten.dtype, Dtype::F16);
        assert_eq!(rewritten.parts[0].read.cast, Some(Dtype::F16));
        let mut streamed = Vec::new();
        let f = File::open(tmp.path()).unwrap();
        TensorReader::new(&f, &rewritten.parts[0].read, key.into()).unwrap().read_to_end(&mut streamed).unwrap();
        assert_eq!(streamed, canonical_f16);

        // Case 3: Genuinely unrelated / garbage matrix fails loudly in BOTH orientations.
        let garbage_f16 = to_f16_bytes(&garbage);
        let (_tmp, set) = write_source_set(&garbage_f16);
        let p = make_planned(key, &[n as u64, n as u64], Dtype::F16, None, &transpose_ops, 0, garbage_f16.len() as u64);
        match probe_component(&set, &fam, "text_encoder_2", &[&p]).unwrap() {
            Probed::Mismatch(_) => {}
            other => panic!("garbage text_projection must be refused, got {other:?}"),
        }
    }

    #[test]
    fn check_refuses_sdxl_single_file_garbage_with_layout_mismatch() {
        let tables = crate::import::engine::tables();
        let sdxl_table_idx = tables.iter().position(|t| t.name == "sdxl.single_file").unwrap();
        let sdxl = family::named("sdxl").unwrap();

        let zeros = vec![0u8; 1280 * 1280 * 2];
        let (_tmp, set) = write_source_set(&zeros);
        let identity_ops = Ops::default();
        let transpose_ops = Ops { permute: Some(vec![1, 0]), ..Ops::default() };

        let mut planned: Vec<Planned> = sdxl.components["text_encoder_2"]
            .keys
            .iter()
            .map(|(k, shape)| {
                let ops = if k == "text_projection.weight" { &transpose_ops } else { &identity_ops };
                let bytes = shape.iter().product::<u64>() * 2;
                make_planned(k, shape, Dtype::F16, None, ops, 0, bytes)
            })
            .collect();

        let recognized = Recognized {
            tables: vec![sdxl_table_idx],
            ..Recognized::default()
        };
        let layout = Layout::default();
        let sources = BTreeMap::new();
        let err = check(&mut Input {
            set: &set,
            tables,
            recognized: &recognized,
            planned: &mut planned,
            layout: &layout,
            sources: &sources,
            gguf: false,
            trained_on: None,
            pinned: &[],
        })
        .unwrap_err();
        assert_eq!(err.code, Code::LAYOUT_MISMATCH);

        let proj = planned.iter().find(|p| p.key == "text_projection.weight").unwrap();
        assert!(proj.is_square_transpose(), "failed check must not mutate planned tensors");
    }

    #[test]
    fn probing_1280x1280_permuted_tensor_issues_single_range_read() {
        let base = 246_705_512u64;
        let n = 1280u64;
        let tensor_bytes = n * n * 2;
        let ops = Ops { permute: Some(vec![1, 0]), ..Ops::default() };
        let p = make_planned("text_projection.weight", &[n, n], Dtype::F16, None, &ops, base, tensor_bytes);

        let header_only = tempfile::NamedTempFile::new().unwrap();
        let mut set = SourceSet::default();
        set.files.push(header_only.path().to_path_buf());
        set.remote.push(Some(Member {
            path: "CyberRealisticPony_V18.0_F16.safetensors".into(),
            at: At::Remote {
                url: "https://example.test/CyberRealisticPony_V18.0_F16.safetensors".into(),
                provider: Provider::Hf,
            },
            length: Some(base + tensor_bytes),
            sha256: None,
        }));

        // Collect probe ranges across all 8 SDXL text_projection blocks.
        let sdxl_blocks = [0u64, 1, 3, 4, 5, 6, 8, 9];
        let mut ranges = Vec::new();
        for b in sdxl_blocks {
            ranges.extend(block_ranges(&p, b * 128, 128));
        }
        assert_eq!(ranges.len(), sdxl_blocks.len());

        let fetches = AtomicUsize::new(0);
        set.read_ranges_with(&ranges, |_member, start, end| {
            fetches.fetch_add(1, Ordering::Relaxed);
            assert_eq!(start, base);
            assert_eq!(end, base + tensor_bytes);
            // Encode (row + 2*col) mod 256 as exact small F16 integers so transposed vs row-major differ clearly.
            let mut buf = Vec::with_capacity((end - start) as usize);
            for r in 0..n {
                for c in 0..n {
                    let val = ((r + 2 * c) % 256) as f32;
                    buf.extend_from_slice(&f32_to_f16(val.to_bits()).to_le_bytes());
                }
            }
            Ok(buf)
        })
        .unwrap();
        assert_eq!(fetches.load(Ordering::Relaxed), 1, "probing [1280, 1280] permute:[1,0] must issue 1 range read");

        // Transposed block 0 reads row 0 of W^T: W[c, 0] = (c % 256).
        let transposed_rows = block(&set, &p, 0, 128).unwrap().unwrap();
        assert_eq!(transposed_rows.len(), 128 * n as usize);
        assert_eq!(transposed_rows[0], 0.0);
        assert_eq!(transposed_rows[1], 1.0);
        assert_eq!(transposed_rows[n as usize], 2.0);

        // Un-transposed fallback block 0 hits the same coalesced cache (0 extra remote fetches)
        // and reads row 0 of W: W[0, c] = (2*c % 256).
        let alt = p.untransposed().unwrap();
        let alt_ranges = block_ranges(&alt, 0, 128);
        set.read_ranges_with(&alt_ranges, |_, _, _| {
            fetches.fetch_add(1, Ordering::Relaxed);
            Ok(Vec::new())
        })
        .unwrap();
        assert_eq!(fetches.load(Ordering::Relaxed), 1);
        let row_major_rows = block(&set, &alt, 0, 128).unwrap().unwrap();
        assert_eq!(row_major_rows[0], 0.0);
        assert_eq!(row_major_rows[1], 2.0);
        assert_eq!(row_major_rows[n as usize], 1.0);
    }
}
