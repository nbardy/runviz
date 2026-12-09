//! Safe vectorized math expression parser & evaluator over columnar `Table` vectors.
//!
//! Supported syntax:
//! - Numbers: `1.5`, `1e-4`, `8.76`
//! - Columns: `bpk`, `loss_xy`, `train.loss`, or `col("train/loss")` for names with `/` or `-`
//! - Operators: `+`, `-`, `*`, `/`, `^` (power), unary `-`, parentheses `(...)`
//! - Functions (NaN-preserving over sparse rows!):
//!   - Elementwise: `abs(v)`, `log(v)`, `log10(v)`, `sqrt(v)`, `exp(v)`, `clip(v, lo, hi)`
//!   - Series: `ema(v, alpha)`, `roll(v, win)`, `roll_min(v, win)`, `roll_max(v, win)`,
//!             `diff(v)`, `cum(v)`, `rate(v, x)`, `norm0(v)`, `ffill(v)`

use crate::data::Table;

#[derive(Clone, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Num(f64),
    Col(String),
    Str(String),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Str(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => { out.push(Tok::Plus); i += 1; }
            '-' => { out.push(Tok::Minus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '^' => { out.push(Tok::Caret); i += 1; }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            '"' | '\'' => {
                let quote = c;
                i += 1;
                let start = i;
                while i < bytes.len() && (bytes[i] as char) != quote {
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(format!("unterminated string in expression '{src}'"));
                }
                out.push(Tok::Str(src[start..i].to_string()));
                i += 1;
            }
            d if d.is_ascii_digit() || (d == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit()) => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                }
                let val = src[start..i]
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number '{}' in '{src}'", &src[start..i]))?;
                out.push(Tok::Num(val));
            }
            a if a.is_ascii_alphabetic() || a == '_' => {
                let start = i;
                while i < bytes.len() {
                    let ch = bytes[i] as char;
                    if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                out.push(Tok::Ident(src[start..i].to_string()));
            }
            _ => return Err(format!("unexpected char '{c}' in expression '{src}'")),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_pow()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_pow()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_unary()?;
        if matches!(self.peek(), Some(Tok::Caret)) {
            self.next();
            let rhs = self.parse_pow()?;
            Ok(Expr::Bin(BinOp::Pow, Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_add()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err(format!("expected ')' after call to {name}"));
                    }
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Col(name))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_add()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err("expected closing ')'".into());
                }
                Ok(inner)
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

pub fn parse_expr(src: &str) -> Result<Expr, String> {
    let toks = tokenize(src)?;
    if toks.is_empty() {
        return Err("empty expression".into());
    }
    let mut p = Parser { toks, pos: 0 };
    let e = p.parse_add()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens in expression '{src}'"));
    }
    Ok(e)
}

/// Evaluate an expression into a `Vec<f64>` of length `table.len`.
pub fn eval_expr(expr: &Expr, table: &Table) -> Result<Vec<f64>, String> {
    let n = table.len;
    match expr {
        Expr::Num(v) => Ok(vec![*v; n]),
        Expr::Str(s) => Err(format!("string literal '{s}' can only be used inside col(\"...\")")),
        Expr::Col(name) => table
            .get_col(name)
            .map(|s| s.to_vec())
            .ok_or_else(|| format!("unknown column '{name}' (available: {})", sample_cols(table))),
        Expr::Neg(inner) => Ok(eval_expr(inner, table)?.into_iter().map(|v| -v).collect()),
        Expr::Bin(op, a, b) => {
            let va = eval_expr(a, table)?;
            let vb = eval_expr(b, table)?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let x = va[i];
                let y = vb[i];
                let r = if !x.is_finite() || !y.is_finite() {
                    f64::NAN
                } else {
                    match op {
                        BinOp::Add => x + y,
                        BinOp::Sub => x - y,
                        BinOp::Mul => x * y,
                        BinOp::Div => if y.abs() < 1e-30 { f64::NAN } else { x / y },
                        BinOp::Pow => {
                            let p = x.powf(y);
                            if p.is_finite() { p } else { f64::NAN }
                        }
                    }
                };
                out.push(r);
            }
            Ok(out)
        }
        Expr::Call(name, args) => eval_call(name, args, table),
    }
}

fn sample_cols(table: &Table) -> String {
    let mut s: Vec<&str> = table.col_order.iter().take(12).map(|s| s.as_str()).collect();
    if table.col_order.len() > 12 {
        s.push("...");
    }
    s.join(", ")
}

fn const_scalar(expr: &Expr, name: &str) -> Result<f64, String> {
    match expr {
        Expr::Num(v) => Ok(*v),
        Expr::Neg(inner) => Ok(-const_scalar(inner, name)?),
        _ => Err(format!("function '{name}' expects a numeric literal parameter")),
    }
}

fn eval_call(name: &str, args: &[Expr], table: &Table) -> Result<Vec<f64>, String> {
    match name {
        "col" => {
            if args.len() != 1 {
                return Err("col(name) takes 1 string argument".into());
            }
            let key = match &args[0] {
                Expr::Str(s) | Expr::Col(s) => s.as_str(),
                _ => return Err("col(...) requires a string literal".into()),
            };
            table
                .get_col(key)
                .map(|s| s.to_vec())
                .ok_or_else(|| format!("unknown column '{key}'"))
        }
        "abs" => map_unary(args, table, "abs", f64::abs),
        "sqrt" => map_unary(args, table, "sqrt", |v| if v >= 0.0 { v.sqrt() } else { f64::NAN }),
        "log" => map_unary(args, table, "log", |v| if v > 0.0 { v.ln() } else { f64::NAN }),
        "log10" => map_unary(args, table, "log10", |v| if v > 0.0 { v.log10() } else { f64::NAN }),
        "exp" => map_unary(args, table, "exp", |v| {
            let r = v.exp();
            if r.is_finite() { r } else { f64::NAN }
        }),
        "clip" => {
            if args.len() != 3 {
                return Err("clip(v, lo, hi) takes 3 arguments".into());
            }
            let v = eval_expr(&args[0], table)?;
            let lo = const_scalar(&args[1], "clip")?;
            let hi = const_scalar(&args[2], "clip")?;
            Ok(v.into_iter().map(|x| if x.is_finite() { x.clamp(lo, hi) } else { f64::NAN }).collect())
        }
        "ema" => {
            if args.len() != 2 {
                return Err("ema(v, alpha) takes 2 arguments (e.g. ema(bpk, 0.9))".into());
            }
            let v = eval_expr(&args[0], table)?;
            let alpha = const_scalar(&args[1], "ema")?.clamp(0.0, 0.9999);
            Ok(apply_ema(&v, alpha))
        }
        "roll" => {
            if args.len() != 2 {
                return Err("roll(v, window) takes 2 arguments".into());
            }
            let v = eval_expr(&args[0], table)?;
            let win = const_scalar(&args[1], "roll")?.max(1.0).round() as usize;
            Ok(apply_roll(&v, win, RollKind::Mean))
        }
        "roll_min" => {
            if args.len() != 2 {
                return Err("roll_min(v, window) takes 2 arguments".into());
            }
            let v = eval_expr(&args[0], table)?;
            let win = const_scalar(&args[1], "roll_min")?.max(1.0).round() as usize;
            Ok(apply_roll(&v, win, RollKind::Min))
        }
        "roll_max" => {
            if args.len() != 2 {
                return Err("roll_max(v, window) takes 2 arguments".into());
            }
            let v = eval_expr(&args[0], table)?;
            let win = const_scalar(&args[1], "roll_max")?.max(1.0).round() as usize;
            Ok(apply_roll(&v, win, RollKind::Max))
        }
        "diff" => {
            if args.len() != 1 {
                return Err("diff(v) takes 1 argument".into());
            }
            let v = eval_expr(&args[0], table)?;
            let mut out = vec![f64::NAN; v.len()];
            let mut prev: Option<f64> = None;
            for (i, &x) in v.iter().enumerate() {
                if x.is_finite() {
                    if let Some(p) = prev {
                        out[i] = x - p;
                    }
                    prev = Some(x);
                }
            }
            Ok(out)
        }
        "cum" => {
            if args.len() != 1 {
                return Err("cum(v) takes 1 argument".into());
            }
            let v = eval_expr(&args[0], table)?;
            let mut out = vec![f64::NAN; v.len()];
            let mut acc = 0.0;
            for (i, &x) in v.iter().enumerate() {
                if x.is_finite() {
                    acc += x;
                    out[i] = acc;
                }
            }
            Ok(out)
        }
        "rate" => {
            if args.len() != 2 {
                return Err("rate(v, x) takes 2 arguments (dv/dx)".into());
            }
            let v = eval_expr(&args[0], table)?;
            let x = eval_expr(&args[1], table)?;
            let mut out = vec![f64::NAN; v.len()];
            let mut prev: Option<(f64, f64)> = None;
            for i in 0..v.len() {
                if v[i].is_finite() && x[i].is_finite() {
                    if let Some((px, pv)) = prev {
                        let dx = x[i] - px;
                        if dx.abs() > 1e-12 {
                            out[i] = (v[i] - pv) / dx;
                        }
                    }
                    prev = Some((x[i], v[i]));
                }
            }
            Ok(out)
        }
        "norm0" => {
            if args.len() != 1 {
                return Err("norm0(v) takes 1 argument".into());
            }
            let v = eval_expr(&args[0], table)?;
            let first = v.iter().copied().find(|x| x.is_finite() && x.abs() > 1e-30);
            let Some(f0) = first else {
                return Ok(vec![f64::NAN; v.len()]);
            };
            Ok(v.into_iter().map(|x| if x.is_finite() { x / f0 } else { f64::NAN }).collect())
        }
        "ffill" => {
            if args.len() != 1 {
                return Err("ffill(v) takes 1 argument".into());
            }
            let v = eval_expr(&args[0], table)?;
            let mut out = vec![f64::NAN; v.len()];
            let mut last = f64::NAN;
            for (i, &x) in v.iter().enumerate() {
                if x.is_finite() {
                    last = x;
                }
                out[i] = last;
            }
            Ok(out)
        }
        _ => Err(format!("unknown function '{name}'")),
    }
}

fn map_unary(args: &[Expr], table: &Table, name: &str, f: fn(f64) -> f64) -> Result<Vec<f64>, String> {
    if args.len() != 1 {
        return Err(format!("{name}(v) takes 1 argument"));
    }
    let v = eval_expr(&args[0], table)?;
    Ok(v.into_iter().map(|x| if x.is_finite() { f(x) } else { f64::NAN }).collect())
}

/// NaN-aware exponential moving average over the valid subsequence (higher alpha = smoother).
pub fn apply_ema(v: &[f64], alpha: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; v.len()];
    let mut state: Option<f64> = None;
    for (i, &x) in v.iter().enumerate() {
        if x.is_finite() {
            let s = match state {
                None => x,
                Some(prev) => alpha * prev + (1.0 - alpha) * x,
            };
            state = Some(s);
            out[i] = s;
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum RollKind {
    Mean,
    Min,
    Max,
}

/// NaN-aware trailing rolling window over the valid subsequence.
pub fn apply_roll(v: &[f64], win: usize, kind: RollKind) -> Vec<f64> {
    let mut out = vec![f64::NAN; v.len()];
    let mut buf: Vec<f64> = Vec::with_capacity(win.max(1));
    let mut pos = 0usize;
    let w = win.max(1);
    for (i, &x) in v.iter().enumerate() {
        if x.is_finite() {
            if buf.len() < w {
                buf.push(x);
            } else {
                buf[pos] = x;
                pos = (pos + 1) % w;
            }
            let val = match kind {
                RollKind::Mean => buf.iter().sum::<f64>() / (buf.len() as f64),
                RollKind::Min => buf.iter().copied().fold(f64::INFINITY, f64::min),
                RollKind::Max => buf.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            };
            out[i] = val;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_equations_and_sparse_ema() {
        let jsonl = "\
{\"step\": 10, \"bpk\": 10.0, \"bpk_xy\": 6.0, \"ms\": 100.0}\n\
{\"step\": 20, \"bpk\": 8.0,  \"ms\": 100.0}\n\
{\"step\": 30, \"bpk\": 6.0,  \"bpk_xy\": 3.0, \"ms\": 100.0}\n";
        let tbl = Table::parse_jsonl("t", jsonl, std::path::Path::new(".")).unwrap();
        let share = eval_expr(&parse_expr("bpk_xy / bpk").unwrap(), &tbl).unwrap();
        assert!((share[0] - 0.6).abs() < 1e-9);
        assert!(share[1].is_nan());
        assert!((share[2] - 0.5).abs() < 1e-9);

        let em = eval_expr(&parse_expr("ema(bpk_xy, 0.5)").unwrap(), &tbl).unwrap();
        assert!((em[0] - 6.0).abs() < 1e-9);
        assert!(em[1].is_nan());
        assert!((em[2] - 4.5).abs() < 1e-9);

        let slope = eval_expr(&parse_expr("rate(bpk, step)").unwrap(), &tbl).unwrap();
        assert!(slope[0].is_nan());
        assert!((slope[1] - (-0.2)).abs() < 1e-9);
        assert!((slope[2] - (-0.2)).abs() < 1e-9);
    }
}
