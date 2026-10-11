//! council — Karpathy's "LLM council" pattern as a reusable lane tool.
//!
//! Same prompt to 2-3 providers, diff the answers, record disagreements
//! as findings. Built for high-stakes judgments: adversarial verdicts,
//! pricing, outreach copy — anywhere a single model's answer is not enough.
//!
//! Usage:
//!   council run --prompt FILE [--system FILE]
//!           [--providers groq,deepseek,ai-router] [--max-tokens N]
//!           [--temperature T] [--threshold F] [--timeout S] [--out DIR]
//!           [--model-ID MODEL]...
//!   council adjudicate --run DIR --truth "..." [--rationale "..."]
//!
//! Credentials: authd surrogates only (see authd.rs). Never raw keys.
//! The ai-router additionally honors ~/workspace/keys/ROUTER_KEY first,
//! per its skill's sanctioned lookup order.

mod authd;
mod council;
mod json;
mod providers;

use json::{arr, obj, strj, Json};
use std::collections::BTreeMap;
use std::process::exit;

const VERSION: &str = "0.1.0";
const DEFAULT_PROVIDERS: &str = "groq,deepseek,ai-router";

fn usage() -> ! {
    eprintln!(
        "council {} — LLM council for high-stakes judgments\n\n\
         council run --prompt FILE [options]\n\
           --system FILE                 optional system prompt\n\
           --providers LIST              comma list (default: {})\n\
           --max-tokens N                default 512\n\
           --temperature T               default 0.2\n\
           --threshold F                 agreement threshold (default 0.35)\n\
           --timeout S                   per-provider timeout secs (default 120)\n\
           --out DIR                     receipt dir (default runs/<utc-ts>/)\n\
           --model-ID MODEL              override model for provider ID\n\
         council adjudicate --run DIR --truth \"...\" [--rationale \"...\"]\n\
           Record ground truth for a past run; updates council-vs-single stats.",
        VERSION, DEFAULT_PROVIDERS
    );
    exit(2);
}

fn utc_stamp() -> String {
    let out = std::process::Command::new("date")
        .arg("-u")
        .arg("+%Y%m%dT%H%M%SZ")
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        Err(_) => "unknown-ts".to_string(),
    }
}

fn date_today() -> String {
    let out = std::process::Command::new("date").arg("+%Y-%m-%d").output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        Err(_) => "unknown-date".to_string(),
    }
}

fn sha256_file(path: &str) -> String {
    let out = std::process::Command::new("sha256sum").arg(path).output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .split_whitespace()
            .next()
            .unwrap_or("?")
            .to_string(),
        _ => "?".to_string(),
    }
}

struct RunArgs {
    prompt: String,
    system: Option<String>,
    providers: Vec<String>,
    max_tokens: u32,
    temperature: f64,
    threshold: f64,
    timeout: u64,
    out: Option<String>,
    models: BTreeMap<String, String>,
}

fn parse_run(args: &[String]) -> RunArgs {
    let mut r = RunArgs {
        prompt: String::new(),
        system: None,
        providers: DEFAULT_PROVIDERS.split(',').map(|s| s.to_string()).collect(),
        max_tokens: 512,
        temperature: 0.2,
        threshold: 0.35,
        timeout: 120,
        out: None,
        models: BTreeMap::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let val = |i: &mut usize| -> String {
            *i += 1;
            if *i >= args.len() {
                eprintln!("missing value for {}", args[*i - 1]);
                usage();
            }
            args[*i].clone()
        };
        if a == "--prompt" {
            r.prompt = val(&mut i);
        } else if a == "--system" {
            r.system = Some(val(&mut i));
        } else if a == "--providers" {
            r.providers = val(&mut i).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        } else if a == "--max-tokens" {
            r.max_tokens = val(&mut i).parse().unwrap_or_else(|_| { eprintln!("bad --max-tokens"); usage() });
        } else if a == "--temperature" {
            r.temperature = val(&mut i).parse().unwrap_or_else(|_| { eprintln!("bad --temperature"); usage() });
        } else if a == "--threshold" {
            r.threshold = val(&mut i).parse().unwrap_or_else(|_| { eprintln!("bad --threshold"); usage() });
        } else if a == "--timeout" {
            r.timeout = val(&mut i).parse().unwrap_or_else(|_| { eprintln!("bad --timeout"); usage() });
        } else if a == "--out" {
            r.out = Some(val(&mut i));
        } else if let Some(rest) = a.strip_prefix("--model-") {
            let id = rest.to_string();
            let m = val(&mut i);
            r.models.insert(id, m);
        } else {
            eprintln!("unknown flag: {}", a);
            usage();
        }
        i += 1;
    }
    if r.prompt.is_empty() || r.providers.is_empty() {
        usage();
    }
    r
}

struct ProviderResult {
    id: String,
    model: String,
    http: Option<u16>,
    ok: bool,
    latency_ms: u128,
    answer: providers::Answer,
}

fn cmd_run(r: RunArgs) -> i32 {
    let prompt = std::fs::read_to_string(&r.prompt).unwrap_or_else(|e| {
        eprintln!("cannot read prompt {}: {}", r.prompt, e);
        exit(2);
    });
    let system = r.system.as_ref().map(|p| {
        std::fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("cannot read system {}: {}", p, e);
            exit(2);
        })
    });

    // Resolve specs + bearers up front (cheap; surrogate fetch is local).
    let mut specs = Vec::new();
    for id in &r.providers {
        let model_ov = r.models.get(id).map(|s| s.as_str());
        match providers::spec(id, model_ov) {
            Ok(s) => specs.push(s),
            Err(e) => {
                eprintln!("provider config error: {}", e);
                return 2;
            }
        }
    }
    let mut bearers = Vec::new();
    for s in &specs {
        match providers::resolve_bearer(s) {
            Ok(b) => bearers.push(b),
            Err(e) => {
                eprintln!("credential error for {}: {}", s.id, e);
                return 2;
            }
        }
    }

    // Fan out: one thread per provider.
    let max_tokens = r.max_tokens;
    let temperature = r.temperature;
    let timeout = r.timeout;
    let sys_ref = system.as_deref();
    let prompt_ref = &prompt;
    let results: Vec<ProviderResult> = std::thread::scope(|scope| {
        let handles: Vec<_> = specs
            .iter()
            .zip(bearers.iter())
            .map(|(spec, bearer)| {
                scope.spawn(move || {
                    let body = providers::request_body(spec, sys_ref, prompt_ref, max_tokens, temperature);
                    let t0 = std::time::Instant::now();
                    let (http, answer) = match providers::call(spec, bearer, &body, timeout) {
                        Ok((code, resp_body)) => (
                            Some(code),
                            providers::parse_answer(code, &resp_body, providers::fallback_fields(&spec.id)),
                        ),
                        Err(e) => (
                            None,
                            providers::Answer {
                                ok: false,
                                text: None,
                                content_source: None,
                                prompt_tokens: None,
                                completion_tokens: None,
                                total_tokens: None,
                                served_model: None,
                                error: Some(e),
                            },
                        ),
                    };
                    ProviderResult {
                        id: spec.id.to_string(),
                        model: spec.model.clone(),
                        http,
                        ok: answer.ok,
                        latency_ms: t0.elapsed().as_millis(),
                        answer,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Analyze disagreements.
    let analysis_input: Vec<(String, Option<String>, bool)> = results
        .iter()
        .map(|pr| (pr.id.clone(), pr.answer.text.clone(), pr.ok))
        .collect();
    let analysis = council::analyze(&analysis_input, r.threshold);

    // Receipt dir.
    let stamp = utc_stamp();
    let out_dir = r.out.clone().unwrap_or_else(|| {
        format!(
            "{}/workspace/council/runs/{}",
            std::env::var("HOME").unwrap_or_else(|_| "~".to_string()),
            stamp
        )
    });
    let answers_dir = format!("{}/answers", out_dir);
    if let Err(e) = std::fs::create_dir_all(&answers_dir) {
        eprintln!("cannot create {}: {}", answers_dir, e);
        return 2;
    }
    let _ = std::fs::write(format!("{}/prompt.txt", out_dir), &prompt);
    if let Some(sys) = &system {
        let _ = std::fs::write(format!("{}/system.txt", out_dir), sys);
    }
    for pr in &results {
        let _ = std::fs::write(
            format!("{}/answers/{}.txt", out_dir, pr.id),
            pr.answer.text.as_deref().unwrap_or("<no answer>"),
        );
    }

    // Build receipt JSON.
    let result_objs: Vec<Json> = results
        .iter()
        .map(|pr| {
            obj(vec![
                ("provider", strj(&pr.id)),
                ("model", strj(&pr.model)),
                ("http", pr.http.map(|c| Json::Num(c as f64)).unwrap_or(Json::Null)),
                ("ok", Json::Bool(pr.ok)),
                ("latency_ms", Json::Num(pr.latency_ms as f64)),
                ("prompt_tokens", pr.answer.prompt_tokens.map(|t| Json::Num(t as f64)).unwrap_or(Json::Null)),
                ("completion_tokens", pr.answer.completion_tokens.map(|t| Json::Num(t as f64)).unwrap_or(Json::Null)),
                ("total_tokens", pr.answer.total_tokens.map(|t| Json::Num(t as f64)).unwrap_or(Json::Null)),
                ("served_model", pr.answer.served_model.as_deref().map(strj).unwrap_or(Json::Null)),
                ("content_source", pr.answer.content_source.as_deref().map(strj).unwrap_or(Json::Null)),
                ("error", pr.answer.error.as_deref().map(strj).unwrap_or(Json::Null)),
            ])
        })
        .collect();
    let pair_objs: Vec<Json> = analysis
        .pairs
        .iter()
        .map(|p| {
            obj(vec![
                ("a", strj(&p.a)),
                ("b", strj(&p.b)),
                ("jaccard", Json::Num((p.jaccard * 1000.0).round() / 1000.0)),
            ])
        })
        .collect();
    let verdict_objs: Vec<Json> = analysis
        .verdicts
        .iter()
        .map(|(id, v)| obj(vec![("provider", strj(id)), ("verdict", strj(v))]))
        .collect();
    let finding_objs: Vec<Json> = analysis
        .findings
        .iter()
        .map(|f| obj(vec![("kind", strj(&f.kind)), ("detail", strj(&f.detail))]))
        .collect();

    let prompt_path = format!("{}/prompt.txt", out_dir);
    let receipt = obj(vec![
        ("council", strj(&format!("council-rs/{}", VERSION))),
        ("ts_utc", strj(&stamp)),
        ("prompt_file", strj(&r.prompt)),
        ("prompt_sha256", strj(&sha256_file(&prompt_path))),
        ("agreement_threshold", Json::Num(r.threshold)),
        ("results", arr(result_objs)),
        ("pairwise", arr(pair_objs)),
        ("verdicts", arr(verdict_objs)),
        ("consensus_verdict", analysis.consensus_verdict.as_deref().map(strj).unwrap_or(Json::Null)),
        ("min_agreement", Json::Num((analysis.min_agreement * 1000.0).round() / 1000.0)),
        ("findings", arr(finding_objs)),
    ]);
    let receipt_path = format!("{}/council.json", out_dir);
    if let Err(e) = std::fs::write(&receipt_path, receipt.render()) {
        eprintln!("cannot write receipt: {}", e);
        return 2;
    }
    let receipt_sha = sha256_file(&receipt_path);

    // Accuracy ledger (council-vs-single over time).
    let council_dir = format!(
        "{}/workspace/council",
        std::env::var("HOME").unwrap_or_else(|_| "~".to_string())
    );
    update_accuracy_new_run(
        &council_dir,
        &stamp,
        &out_dir,
        &sha256_file(&prompt_path),
        &results,
        &analysis,
    );
    let stats = accuracy_stats(&council_dir);

    // Model-behavior ledger entry.
    append_behavior_ledger(&results, &analysis, &out_dir, &receipt_sha, &stats);

    // Human summary.
    println!("council run {} ({} providers)", stamp, results.len());
    for pr in &results {
        let lat = format!("{}ms", pr.latency_ms);
        let toks = pr
            .answer
            .completion_tokens
            .map(|t| format!("{} tok", t))
            .unwrap_or_else(|| "-".to_string());
        let status = if pr.ok { "OK" } else { "FAIL" };
        println!("  [{}] {} {} {} {}", status, pr.id, pr.model, lat, toks);
    }
    println!("min agreement: {:.3} (threshold {:.2})", analysis.min_agreement, r.threshold);
    match &analysis.consensus_verdict {
        Some(v) => println!("consensus verdict: {}", v),
        None => println!("consensus verdict: none"),
    }
    println!("findings ({}):", analysis.findings.len());
    for f in &analysis.findings {
        println!("  - [{}] {}", f.kind, f.detail);
    }
    println!("receipt: {}", receipt_path);
    println!("receipt sha256: {}", receipt_sha);
    0
}

fn accuracy_path(council_dir: &str) -> String {
    format!("{}/accuracy.json", council_dir)
}

fn read_accuracy(council_dir: &str) -> Json {
    let p = accuracy_path(council_dir);
    std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| json::parse(&s).ok())
        .unwrap_or_else(|| {
            obj(vec![
                ("runs", arr(vec![])),
                ("adjudicated", Json::Num(0.0)),
                ("council_correct", Json::Num(0.0)),
                ("single_correct", obj(vec![])),
            ])
        })
}

fn write_accuracy(council_dir: &str, acc: &Json) {
    let _ = std::fs::write(accuracy_path(council_dir), acc.render());
}

fn norm_verdict(v: &str) -> String {
    v.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

fn update_accuracy_new_run(
    council_dir: &str,
    stamp: &str,
    out_dir: &str,
    prompt_sha: &str,
    results: &[ProviderResult],
    analysis: &council::Analysis,
) {
    let mut acc = read_accuracy(council_dir);
    let single_verdicts: Vec<Json> = analysis
        .verdicts
        .iter()
        .map(|(id, v)| obj(vec![("provider", strj(id)), ("verdict", strj(v))]))
        .collect();
    let run = obj(vec![
        ("ts", strj(stamp)),
        ("dir", strj(out_dir)),
        ("prompt_sha256", strj(prompt_sha)),
        ("providers", arr(results.iter().map(|r| strj(&r.id)).collect())),
        ("consensus_verdict", analysis.consensus_verdict.as_deref().map(strj).unwrap_or(Json::Null)),
        ("single_verdicts", arr(single_verdicts)),
        ("truth", Json::Null),
        ("council_correct", Json::Null),
    ]);
    if let Json::Obj(pairs) = &mut acc {
        if let Some((_, Json::Arr(runs))) = pairs.iter_mut().find(|(k, _)| k == "runs") {
            runs.push(run);
        }
    }
    write_accuracy(council_dir, &acc);
}

/// (adjudicated, council_correct, {provider: correct_count})
fn accuracy_stats(council_dir: &str) -> (u64, u64, BTreeMap<String, u64>) {
    let acc = read_accuracy(council_dir);
    let mut single: BTreeMap<String, u64> = BTreeMap::new();
    let mut adj = 0u64;
    let mut cc = 0u64;
    if let Some(Json::Arr(runs)) = acc.get("runs") {
        for run in runs {
            let truth = run.get("truth").and_then(|v| v.as_str());
            if truth.is_none() {
                continue;
            }
            adj += 1;
            if run.get("council_correct") == Some(&Json::Bool(true)) {
                cc += 1;
            }
            if let Some(Json::Arr(sv)) = run.get("single_verdicts") {
                for s in sv {
                    if let (Some(id), Some(v)) = (
                        s.get("provider").and_then(|x| x.as_str()),
                        s.get("verdict").and_then(|x| x.as_str()),
                    ) {
                        if norm_verdict(v) == norm_verdict(truth.unwrap()) {
                            *single.entry(id.to_string()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }
    (adj, cc, single)
}

fn append_behavior_ledger(
    results: &[ProviderResult],
    analysis: &council::Analysis,
    out_dir: &str,
    receipt_sha: &str,
    stats: &(u64, u64, BTreeMap<String, u64>),
) {
    let home = std::env::var("HOME").unwrap_or_else(|_| "~".to_string());
    let ledger = format!("{}/workspace/model-behavior/LEDGER.md", home);
    let prov_desc: Vec<String> = results
        .iter()
        .map(|pr| {
            format!(
                "{} {} ({}ms{})",
                pr.id,
                pr.model,
                pr.latency_ms,
                if pr.ok { "" } else { ", FAIL" }
            )
        })
        .collect();
    let (adj, cc, single) = stats;
    let single_desc = if single.is_empty() {
        "no adjudicated single-provider scores yet".to_string()
    } else {
        single.iter().map(|(k, v)| format!("{} {}/{}", k, v, adj)).collect::<Vec<_>>().join(", ")
    };
    let verdict_line = match &analysis.consensus_verdict {
        Some(v) => format!("consensus: {}", v),
        None => "no consensus verdict".to_string(),
    };
    let entry = format!(
        "\n## {} — council-rs run ({} members)\n\
         **Behavior:** council convened: {}. min pairwise agreement {:.3} (threshold {:.2}); {}; {} finding(s): {}.\n\
         **Evidence:** receipt {}/council.json (sha256 {}); per-provider answers in {}/answers/.\n\
         **Routing:** council-vs-single accuracy: {} adjudicated runs, council correct {}/{}; single-provider correct: {}.\n\
         **Council-vs-single:** pending further adjudication — record ground truth with `council adjudicate --run {}`.\n",
        date_today(),
        results.len(),
        prov_desc.join(", "),
        analysis.min_agreement,
        0.35,
        verdict_line,
        analysis.findings.len(),
        analysis.findings.iter().map(|f| f.kind.as_str()).collect::<Vec<_>>().join(", "),
        out_dir,
        &receipt_sha[..16.min(receipt_sha.len())],
        out_dir,
        adj,
        cc,
        adj,
        single_desc,
        out_dir,
    );
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ledger)
        .expect("cannot open model-behavior LEDGER.md");
    use std::io::Write;
    let _ = f.write_all(entry.as_bytes());
}

fn cmd_adjudicate(dir: &str, truth: &str, rationale: Option<&str>) -> i32 {
    let receipt_path = format!("{}/council.json", dir.trim_end_matches('/'));
    let receipt_text = std::fs::read_to_string(&receipt_path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {}", receipt_path, e);
        exit(2);
    });
    let receipt = json::parse(&receipt_text).unwrap_or_else(|e| {
        eprintln!("bad receipt JSON: {}", e);
        exit(2);
    });
    let consensus = receipt
        .get("consensus_verdict")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let mut single_verdicts: BTreeMap<String, String> = BTreeMap::new();
    if let Some(Json::Arr(vs)) = receipt.get("verdicts") {
        for v in vs {
            if let (Some(id), Some(ver)) = (
                v.get("provider").and_then(|x| x.as_str()),
                v.get("verdict").and_then(|x| x.as_str()),
            ) {
                single_verdicts.insert(id.to_string(), ver.to_string());
            }
        }
    }
    let council_correct = consensus.as_deref().map(|c| norm_verdict(c) == norm_verdict(truth)).unwrap_or(false);
    let mut single_correct: BTreeMap<String, bool> = BTreeMap::new();
    for (id, v) in &single_verdicts {
        single_correct.insert(id.clone(), norm_verdict(v) == norm_verdict(truth));
    }

    // Update accuracy.json: match run by dir.
    let home = std::env::var("HOME").unwrap_or_else(|_| "~".to_string());
    let council_dir = format!("{}/workspace/council", home);
    let mut acc = read_accuracy(&council_dir);
    let mut matched = false;
    if let Json::Obj(pairs) = &mut acc {
        if let Some((_, Json::Arr(runs))) = pairs.iter_mut().find(|(k, _)| k == "runs") {
            for run in runs.iter_mut() {
                let run_dir = run.get("dir").and_then(|v| v.as_str()).unwrap_or("");
                if run_dir == dir.trim_end_matches('/') {
                    if let Json::Obj(rp) = run {
                        for (k, v) in rp.iter_mut() {
                            if k == "truth" {
                                *v = strj(truth);
                            } else if k == "council_correct" {
                                *v = Json::Bool(council_correct);
                            }
                        }
                    }
                    matched = true;
                    break;
                }
            }
        }
    }
    if !matched {
        eprintln!("no accuracy.json run matches dir {}", dir);
        return 2;
    }
    write_accuracy(&council_dir, &acc);
    let (adj, cc, single) = accuracy_stats(&council_dir);

    // Append adjudication note to the behavior ledger (append-only).
    let ledger = format!("{}/workspace/model-behavior/LEDGER.md", home);
    let single_desc: Vec<String> = single_correct
        .iter()
        .map(|(id, ok)| format!("{}={}", id, if *ok { "correct" } else { "wrong" }))
        .collect();
    let entry = format!(
        "\n## {} — council adjudication ({})\n\
         **Behavior:** ground truth recorded: \"{}\". council consensus was {}; single verdicts: {}.\n\
         **Evidence:** receipt {}/council.json{}. \n\
         **Routing:** council-vs-single accuracy now: {} adjudicated, council {}/{}; {}\n",
        date_today(),
        dir.trim_end_matches('/'),
        truth,
        if council_correct { "CORRECT" } else { "WRONG" },
        single_desc.join(", "),
        dir.trim_end_matches('/'),
        rationale.map(|r| format!(" rationale: {}", r)).unwrap_or_default(),
        adj,
        cc,
        adj,
        single.iter().map(|(k, v)| format!("{} {}/{}", k, v, adj)).collect::<Vec<_>>().join(", "),
    );
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ledger)
        .expect("cannot open model-behavior LEDGER.md");
    use std::io::Write;
    let _ = f.write_all(entry.as_bytes());

    println!("adjudicated {}: council {}", dir, if council_correct { "CORRECT" } else { "WRONG" });
    println!("council-vs-single: {}/{} adjudicated council-correct", cc, adj);
    0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let code = match args[0].as_str() {
        "run" => cmd_run(parse_run(&args[1..])),
        "adjudicate" => {
            let mut dir = String::new();
            let mut truth = String::new();
            let mut rationale: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--run" => {
                        i += 1;
                        if i < args.len() {
                            dir = args[i].clone();
                        }
                    }
                    "--truth" => {
                        i += 1;
                        if i < args.len() {
                            truth = args[i].clone();
                        }
                    }
                    "--rationale" => {
                        i += 1;
                        if i < args.len() {
                            rationale = Some(args[i].clone());
                        }
                    }
                    _ => {
                        eprintln!("unknown flag: {}", args[i]);
                        usage();
                    }
                }
                i += 1;
            }
            if dir.is_empty() || truth.is_empty() {
                eprintln!("adjudicate needs --run DIR --truth \"...\"");
                usage();
            }
            cmd_adjudicate(&dir, &truth, rationale.as_deref())
        }
        "--version" | "-V" => {
            println!("council {}", VERSION);
            0
        }
        _ => usage(),
    };
    exit(code);
}
