//! Council disagreement analysis — fully deterministic.
//!
//! Every council member answers the same prompt. We then:
//!   1. Extract a one-line verdict (`VERDICT: ...`) when the prompt asked
//!      for one — verdict splits are first-class findings.
//!   2. Compute pairwise Jaccard agreement over normalized token sets.
//!      Pairs below the agreement threshold are `divergence` findings.
//!   3. Provider failures (HTTP error / empty content) are `provider-error`
//!      findings — never silently dropped.
//!
//! Disagreement is the product: a council that always agrees taught you
//! nothing a single model couldn't.

use std::collections::{BTreeMap, HashSet};

/// Normalize answer text into a token set: lowercase, alphanumeric runs,
/// drop single-char noise tokens.
pub fn token_set(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(|t| t.to_string())
        .collect()
}

/// Jaccard similarity of two token sets. 1.0 = identical, 0.0 = disjoint.
/// Two empty sets agree vacuously (1.0) — callers treat empties as errors first.
pub fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union == 0.0 {
        1.0
    } else {
        inter / union
    }
}

/// Extract the verdict line: first line whose trimmed text starts with
/// `VERDICT:` (case-insensitive). Returns the verdict body, whitespace-
/// collapsed. None when no verdict line is present.
pub fn extract_verdict(text: &str) -> Option<String> {
    for line in text.lines() {
        let t = line.trim();
        if t.len() >= 8 && t[..8].eq_ignore_ascii_case("verdict:") {
            let body: String = t[8..].split_whitespace().collect::<Vec<_>>().join(" ");
            if !body.is_empty() {
                return Some(body);
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct Finding {
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct PairAgreement {
    pub a: String,
    pub b: String,
    pub jaccard: f64,
}

#[derive(Debug)]
pub struct Analysis {
    pub pairs: Vec<PairAgreement>,
    pub verdicts: BTreeMap<String, String>,
    pub consensus_verdict: Option<String>,
    pub min_agreement: f64,
    pub findings: Vec<Finding>,
}

/// Run the full disagreement analysis over (provider_id, answer_text).
/// `ok` marks which answers are usable; unusable ones become provider-error
/// findings and are excluded from agreement math.
pub fn analyze(
    answers: &[(String, Option<String>, bool)],
    agreement_threshold: f64,
) -> Analysis {
    let usable: Vec<(&String, &String)> = answers
        .iter()
        .filter_map(|(id, text, ok)| {
            if *ok {
                text.as_ref().map(|t| (id, t))
            } else {
                None
            }
        })
        .collect();

    let mut findings: Vec<Finding> = Vec::new();

    for (id, _text, ok) in answers {
        if !ok {
            findings.push(Finding {
                kind: "provider-error".to_string(),
                detail: format!("{}: answer unusable (error recorded in receipt)", id),
            });
        }
    }

    let sets: Vec<(&String, HashSet<String>)> =
        usable.iter().map(|(id, t)| (*id, token_set(t))).collect();

    let mut pairs: Vec<PairAgreement> = Vec::new();
    let mut min_agreement = 1.0;
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            let jx = jaccard(&sets[i].1, &sets[j].1);
            if jx < min_agreement {
                min_agreement = jx;
            }
            pairs.push(PairAgreement {
                a: sets[i].0.clone(),
                b: sets[j].0.clone(),
                jaccard: jx,
            });
            if jx < agreement_threshold {
                findings.push(Finding {
                    kind: "divergence".to_string(),
                    detail: format!(
                        "{} vs {}: agreement {:.3} < threshold {:.2}",
                        sets[i].0, sets[j].0, jx, agreement_threshold
                    ),
                });
            }
        }
    }
    if sets.len() < 2 {
        min_agreement = 0.0;
    }

    // Verdicts.
    let mut verdicts: BTreeMap<String, String> = BTreeMap::new();
    for (id, text) in &usable {
        if let Some(v) = extract_verdict(text) {
            verdicts.insert((*id).clone(), v);
        }
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for v in verdicts.values() {
        *counts.entry(v.to_lowercase()).or_insert(0) += 1;
    }
    let consensus_verdict = counts
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(b.0)))
        .map(|(v, _)| v.clone());

    let distinct: HashSet<String> = verdicts.values().map(|v| v.to_lowercase()).collect();
    if distinct.len() > 1 {
        let parts: Vec<String> = verdicts
            .iter()
            .map(|(id, v)| format!("{}=\"{}\"", id, v))
            .collect();
        findings.push(Finding {
            kind: "verdict-split".to_string(),
            detail: format!("council split on verdict: {}", parts.join(", ")),
        });
    } else if verdicts.len() >= 2 {
        findings.push(Finding {
            kind: "consensus".to_string(),
            detail: format!(
                "council unanimous ({} members): {}",
                verdicts.len(),
                consensus_verdict.clone().unwrap_or_default()
            ),
        });
    } else if verdicts.len() == 1 {
        let (id, v) = verdicts.iter().next().unwrap();
        findings.push(Finding {
            kind: "single-verdict".to_string(),
            detail: format!(
                "only {} rendered a verdict ({}); no agreement check possible",
                id, v
            ),
        });
    }

    Analysis {
        pairs,
        verdicts,
        consensus_verdict,
        min_agreement,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_set_normalizes() {
        let s = token_set("Hello, HELLO world! a I");
        assert!(s.contains("hello"));
        assert!(s.contains("world"));
        assert!(!s.contains("a"), "single-char tokens dropped");
        assert!(!s.contains("i"));
    }

    #[test]
    fn jaccard_identical_and_disjoint() {
        let a = token_set("the quick brown fox");
        let b = token_set("the quick brown fox");
        assert!((jaccard(&a, &b) - 1.0).abs() < 1e-9);
        let c = token_set("zebra xylophone quasar");
        assert!((jaccard(&a, &c) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn jaccard_partial() {
        let a = token_set("alpha beta gamma");
        let b = token_set("alpha beta delta");
        // inter=2, union=4 -> 0.5
        assert!((jaccard(&a, &b) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn extract_verdict_variants() {
        assert_eq!(
            extract_verdict("Some reasoning.\nVERDICT: raise the price to $40/hr"),
            Some("raise the price to $40/hr".to_string())
        );
        assert_eq!(
            extract_verdict("verdict:   keep  it  simple "),
            Some("keep it simple".to_string())
        );
        assert_eq!(extract_verdict("no verdict here"), None);
        assert_eq!(extract_verdict("VERDICT:"), None);
    }

    #[test]
    fn analyze_detects_verdict_split() {
        let answers = vec![
            ("groq".to_string(), Some("Analysis...\nVERDICT: raise price".to_string()), true),
            ("deepseek".to_string(), Some("Other view.\nVERDICT: keep price".to_string()), true),
        ];
        let a = analyze(&answers, 0.0); // threshold 0 kills divergence findings
        assert!(a.findings.iter().any(|f| f.kind == "verdict-split"), "findings: {:?}", a.findings.iter().map(|f| &f.kind).collect::<Vec<_>>());
        assert!(a.consensus_verdict.is_some());
    }

    #[test]
    fn analyze_unanimous_consensus() {
        let answers = vec![
            ("groq".to_string(), Some("X\nVERDICT: ship it".to_string()), true),
            ("deepseek".to_string(), Some("Y\nVERDICT: SHIP IT".to_string()), true),
        ];
        let a = analyze(&answers, 0.9);
        assert!(a.findings.iter().any(|f| f.kind == "consensus"));
        assert!(!a.findings.iter().any(|f| f.kind == "verdict-split"));
    }

    #[test]
    fn analyze_single_verdict_not_called_unanimous() {
        let answers = vec![
            ("groq".to_string(), Some("X\nVERDICT: ship it".to_string()), true),
            ("deepseek".to_string(), Some("long reasoning, no verdict line".to_string()), true),
        ];
        let a = analyze(&answers, 0.0);
        assert!(!a.findings.iter().any(|f| f.kind == "consensus"));
        assert!(a.findings.iter().any(|f| f.kind == "single-verdict"));
    }

    #[test]
    fn analyze_flags_divergence_and_provider_error() {
        let answers = vec![
            ("groq".to_string(), Some("the quick brown fox jumps over".to_string()), true),
            ("deepseek".to_string(), Some("quantum entanglement superposition qubit".to_string()), true),
            ("ai-router".to_string(), None, false),
        ];
        let a = analyze(&answers, 0.35);
        assert!(a.findings.iter().any(|f| f.kind == "divergence"));
        assert!(a.findings.iter().any(|f| f.kind == "provider-error"));
        assert_eq!(a.pairs.len(), 1);
        assert!(a.min_agreement < 0.35);
    }

    #[test]
    fn analyze_no_verdicts_no_verdict_findings() {
        let answers = vec![
            ("a".to_string(), Some("alpha beta gamma delta".to_string()), true),
            ("b".to_string(), Some("alpha beta gamma epsilon".to_string()), true),
        ];
        let a = analyze(&answers, 0.0);
        assert!(a.verdicts.is_empty());
        assert!(!a.findings.iter().any(|f| f.kind == "verdict-split" || f.kind == "consensus"));
    }
}
