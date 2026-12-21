//! XSS lint regression test for the embedded SPAs
//! (spec: black-october-security-hardening, task 12, Req 5;
//! admin-panel-parity-remediation Req 21 / F-39).
//!
//! Scans the same static assets that rust-embed embeds into the binary and
//! fails when an `innerHTML`/`outerHTML`/`insertAdjacentHTML` sink — or a
//! `document.write(...)` call or `location.hash`/`location.href` write —
//! references a dynamic value (bare variable or concatenation with an
//! identifier, or a template-literal interpolation) unless every dynamic
//! operand on the sink statement is wrapped in an `escapeHtml(`/`esc(`
//! call, or the statement carries a reviewed `xss-audit:` marker (on the
//! sink line or the line directly above it). Compound assignments
//! (`innerHTML +=`) and multi-line statements (operand on a continuation
//! line) are folded into one statement before analysis.

static ADMIN_INDEX: &str = include_str!("../src/admin/static/index.html");
static DASHBOARD_INDEX: &str = include_str!("../src/dashboard/static/index.html");

/// Remove quoted string literals (including their contents) so remaining
/// identifier characters prove a dynamic reference on the RHS.
fn strip_string_literals(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' || c == '"' || c == '`' {
            let quote = c;
            while let Some(nc) = chars.next() {
                if nc == '\\' {
                    chars.next();
                    continue;
                }
                if nc == quote {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Strip comments (`// ...` and `/* ... */`) so an escape call mentioned in
/// a trailing comment cannot satisfy the escape requirement, and so
/// commented-out sink lines are never flagged. Comment openers inside
/// quoted string literals (e.g. a `'http://host/path'` URL) are content,
/// not comments, so they are preserved verbatim.
fn strip_comments(s: &str) -> String {
 let mut out = String::new();
 let mut chars = s.chars().peekable();
 let mut in_line_comment = false;
 let mut in_block_comment = false;
 while let Some(c) = chars.next() {
 if in_line_comment {
 if c == '\n' {
 in_line_comment = false;
 out.push(c);
 }
 continue;
 }
 if in_block_comment {
 if c == '*' && chars.peek() == Some(&'/') {
 chars.next();
 in_block_comment = false;
 }
 continue;
 }
 if c == '\'' || c == '"' || c == '`' {
 let quote = c;
 out.push(c);
 while let Some(nc) = chars.next() {
 out.push(nc);
 if nc == '\\' {
 if let Some(esc) = chars.next() {
 out.push(esc);
 }
 continue;
 }
 if nc == quote {
 break;
 }
 }
 continue;
 }
 match c {
 '/' if chars.peek() == Some(&'/') => {
 chars.next();
 in_line_comment = true;
 }
 '/' if chars.peek() == Some(&'*') => {
 chars.next();
 in_block_comment = true;
 }
 _ => out.push(c),
 }
 }
 out
}

/// True when every non-literal (dynamic) operand inside `expr` is wrapped in
/// an escape call (`escapeHtml(...)` / `escHtml(...)` / `esc(...)`).
///
/// S10 tightening: the old heuristic passed a line when `esc(`/`escapeHtml(`
/// appeared ANYWHERE on it, so `desc(x)` or another substring spoof could
/// silence a sink that also concatenated a raw variable. This operand-level
/// check requires each dynamic operand to be an escape call by itself:
/// escape calls are matched at identifier boundaries and their whole
/// balanced-paren argument list is removed; any surviving identifier
/// character is an unescaped dynamic operand.
fn dynamic_operands_all_escaped(expr: &str) -> bool {
    let stripped = strip_string_literals(expr);
    let chars: Vec<char> = stripped.chars().collect();
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    let escapes = ["escapeHtml", "escHtml", "esc"];
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let mut matched = None;
        for name in escapes {
            let n = name.chars().count();
            let starts = chars[i..].len() >= n + 1
                && chars[i..i + n].iter().collect::<String>() == name
                && chars[i + n] == '('
                && (i == 0 || !is_word(chars[i - 1]));
            if starts {
                matched = Some(n);
                break;
            }
        }
        if let Some(n) = matched {
            // Skip the escape call's balanced argument list wholesale.
            let mut depth = 0usize;
            let mut j = i + n;
            while j < chars.len() {
                if chars[j] == '(' {
                    depth += 1;
                } else if chars[j] == ')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            i = (j + 1).min(chars.len());
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    !out.chars()
        .any(|c| c.is_ascii_alphabetic() || c == '_' || c == '$')
}

/// After a sink property, accept a plain (`=`) or compound (`+=`)
/// assignment operator and return the RHS. Comparisons (`==`, `===`),
/// arrow functions (`=>`) and reads (`||`, `.replace(`, `;`) return None.
fn assignment_rhs(after: &str) -> Option<&str> {
 let t = after.trim_start();
 if let Some(rest) = t.strip_prefix("+=") {
 return Some(rest);
 }
 if let Some(rest) = t.strip_prefix('=') {
 // Reject `==`/`===` (comparison) and `=>` (arrow function).
 if rest.starts_with('=') || rest.starts_with('>') {
 return None;
 }
 return Some(rest);
 }
 None
}

/// Property writes that render raw HTML (`innerHTML`/`outerHTML`) or
/// navigate (`location.hash`/`location.href`), and HTML-writing calls
/// (`insertAdjacentHTML(`/`document.write(`).
const SINK_PROPERTIES: [&str; 4] = [".innerHTML", ".outerHTML", "location.hash", "location.href"];
const SINK_CALLS: [&str; 3] = ["insertAdjacentHTML(", "document.write(", "document.writeln("];

/// Every operand flowing into a sink in `code`: each assignment RHS and
/// each call argument list. A statement with a read before the write
/// (`a.innerHTML.replace(..)` then `b.innerHTML = x`) still yields the
/// write operand.
fn sink_operands(code: &str) -> Vec<&str> {
 let mut operands = Vec::new();
 for prop in SINK_PROPERTIES {
 let mut search_from = 0;
 while let Some(off) = code[search_from..].find(prop) {
 let pos = search_from + off;
 let after = &code[pos + prop.len()..];
 // `location.*` needles need an identifier boundary so
 // `myLocation.hash` is not treated as a location write; `.innerHTML`
 // style needles already start on a property dot.
 let boundary_ok = prop.starts_with('.')
 || pos == 0
 || {
 let prev = code[..pos].chars().last().unwrap_or(' ');
 !(prev.is_ascii_alphanumeric() || prev == '_' || prev == '$')
 };
 if boundary_ok {
 if let Some(rhs) = assignment_rhs(after) {
 operands.push(rhs);
 }
 }
 search_from = pos + prop.len();
 }
 }
 for call in SINK_CALLS {
 let mut search_from = 0;
 while let Some(off) = code[search_from..].find(call) {
 let pos = search_from + off;
 operands.push(&code[pos + call.len()..]);
 search_from = pos + call.len();
 }
 }
 operands
}

/// True when a statement's code ends mid-expression (trailing `+`, or a
/// trailing assignment `=`), so an operand continues on the next line.
fn statement_continues(code: &str) -> bool {
 let t = code.trim_end();
 t.ends_with('+')
 || (t.ends_with('=')
 && !t.ends_with("==")
 && !t.ends_with("<=")
 && !t.ends_with(">=")
 && !t.ends_with("!="))
}

/// Violation kind for one sink operand, or None when the operand is
/// static or fully escaped. S10: the escape heuristic is operand-level
/// (see `dynamic_operands_all_escaped`); a bare `esc(` substring anywhere
/// on the line no longer silences a sink.
fn operand_violation(rhs: &str) -> Option<&'static str> {
 if rhs.contains("${") {
 let literal_interpolation_only = {
 // Template literal with only literal/escaped content still
 // interpolates dynamically unless each `${...}` wraps an
 // escape call; check the template as a whole.
 let template = rhs.trim().strip_suffix(';').unwrap_or(rhs.trim());
 template.starts_with('`')
 && template.ends_with('`')
 && template.matches("${").count() > 0
 && template_interpolations_all_escaped(template)
 };
 if !literal_interpolation_only {
 return Some("template interpolation into HTML sink");
 }
 }
 if !dynamic_operands_all_escaped(rhs) {
 return Some("dynamic value into HTML sink without escaping or review marker");
 }
 None
}

fn lint_asset(name: &str, source: &str) -> Vec<String> {
 let mut violations = Vec::new();
 let lines: Vec<&str> = source.lines().collect();
 let mut i = 0;
 while i < lines.len() {
 let trimmed = lines[i].trim_start();
 if trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
 i += 1;
 continue;
 }
 // Multi-line statements: fold continuation lines into one statement so
 // an operand on the line below a sink (`el.innerHTML = '<b>' +` / `=`)
 // is analyzed as part of the sink's RHS. Comments are stripped per
 // physical line, so a trailing `// ...` cannot fake a continuation and
 // an escape call in a comment cannot satisfy the escape requirement.
 let start = i;
 let mut code = strip_comments(lines[i]);
 while statement_continues(&code) && i + 1 < lines.len() {
 i += 1;
 code.push(' ');
 code.push_str(&strip_comments(lines[i]));
 }
 let sink_line = lines[start];
 let operands = sink_operands(&code);
 if !operands.is_empty() {
 // Reviewed allowlist: marker comment on the sink line, right above
 // it, or on any folded continuation line of the statement.
 let reviewed = sink_line.contains("xss-audit:")
 || (start > 0 && lines[start - 1].contains("xss-audit:"))
 || lines[start..=i].iter().any(|l| l.contains("xss-audit:"));
 if let Some(kind) = operands
 .iter()
 .find_map(|rhs| operand_violation(rhs))
 .filter(|_| !reviewed)
 {
 violations.push(format!(
 "{name}:{}: {kind}: {}",
 start + 1,
 sink_line.trim()
 ));
 }
 }
 i += 1;
 }
 violations
}

/// Every `${...}` interpolation inside a template literal must itself be an
/// escape call (`esc(...)`/`escapeHtml(...)`) for the sink to pass.
fn template_interpolations_all_escaped(template: &str) -> bool {
    let mut rest = template;
    while let Some(start) = rest.find("${") {
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return false;
        };
        let inner = &after[..end];
        let inner_trim = inner.trim();
        let escaped = (inner_trim.starts_with("esc(") || inner_trim.starts_with("escapeHtml("))
            && inner_trim.ends_with(')');
        if !escaped {
            return false;
        }
        rest = &after[end + 1..];
    }
    true
}

#[test]
fn xss_lint_embedded_uis_have_no_unescaped_dynamic_html_sinks() {
    let mut violations = lint_asset("admin/static/index.html", ADMIN_INDEX);
    violations.extend(lint_asset("dashboard/static/index.html", DASHBOARD_INDEX));
    assert!(
        violations.is_empty(),
        "unescaped dynamic HTML sinks found (escape the value, use DOM \
construction, or add a reviewed `xss-audit:` marker with \
justification):\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Fail-case coverage (task T1): the lint must RETURN violations for the
// canonical bypass shapes; presence of `esc(`/`escapeHtml(` text anywhere on
// the line must not silence a sink (S10).
// ---------------------------------------------------------------------------

fn count_violations(source: &str) -> Vec<String> {
    lint_asset("fixture.html", source)
}

#[test]
fn xss_lint_flags_bare_variable_inner_html_sink() {
    let violations = count_violations("el.innerHTML = userData;");
    assert_eq!(
        violations.len(),
        1,
        "bare variable sink must flag: {violations:?}"
    );
    assert!(
        violations[0].contains("fixture.html:1"),
        "{}",
        violations[0]
    );
}

#[test]
fn xss_lint_flags_template_interpolation_into_inner_html() {
    let violations = count_violations("el.innerHTML = `<b>${userName}</b>`;");
    assert_eq!(
        violations.len(),
        1,
        "template interpolation sink must flag: {violations:?}"
    );
    assert!(
        violations[0].contains("template interpolation"),
        "{}",
        violations[0]
    );
}

#[test]
fn xss_lint_flags_unescaped_operand_despite_escape_call_elsewhere() {
    // `desc(` spoofing (S10): substring `esc(` inside another identifier plus
    // a raw concatenated operand must NOT silence the sink.
    let spoof = "el.innerHTML = '<b>' + desc(row.name) + '</b>' + rawHtml;";
    let violations = count_violations(spoof);
    assert_eq!(
        violations.len(),
        1,
        "desc( substring spoof must not silence the sink: {violations:?}"
    );
    // Same shape but with a real trailing escape call and one raw operand:
    // still a violation (EVERY dynamic operand must be escaped).
    let mixed = "el.innerHTML = '<i>' + esc(safe) + '</i>' + rawHtml;";
    let violations = count_violations(mixed);
    assert_eq!(
        violations.len(),
        1,
        "partially escaped concatenation must flag: {violations:?}"
    );
}

#[test]
fn xss_lint_flags_insert_adjacent_html_variant() {
    let violations =
        count_violations("el.insertAdjacentHTML('beforeend', '<b>' + userInput + '</b>');");
    assert_eq!(
        violations.len(),
        1,
        "insertAdjacentHTML dynamic argument must flag: {violations:?}"
    );
    assert!(
        violations[0].contains("fixture.html:1"),
        "{}",
        violations[0]
    );
}

// ---------------------------------------------------------------------------
// Extended sink coverage (admin-panel-parity-remediation Req 21 / F-39):
// outerHTML, compound `innerHTML +=`, multi-line statements,
// document.write and location.hash/href writes.
// ---------------------------------------------------------------------------

#[test]
fn xss_lint_flags_outer_html_assignment_with_dynamic_operand() {
 let violations = count_violations("el.outerHTML = userData;");
 assert_eq!(
 violations.len(),
 1,
 "bare variable outerHTML sink must flag: {violations:?}"
 );
 assert!(
 violations[0].contains("fixture.html:1"),
 "{}",
 violations[0]
 );
 assert_eq!(
 count_violations("card.outerHTML = `<b>${userName}</b>`;").len(),
 1,
 "template interpolation into outerHTML must flag"
 );
 // Escaped / static outerHTML writes pass.
 assert!(count_violations("el.outerHTML = '<b>' + escapeHtml(userName) + '</b>';").is_empty());
 assert!(count_violations("el.outerHTML = '<span>ok</span>';").is_empty());
}

#[test]
fn xss_lint_flags_compound_inner_html_append() {
 let violations = count_violations("el.innerHTML += userData;");
 assert_eq!(
 violations.len(),
 1,
 "compound innerHTML += with a dynamic operand must flag: {violations:?}"
 );
 assert_eq!(
 count_violations("list.innerHTML += '<b>' + userName + '</b>';").len(),
 1,
 "compound innerHTML += concatenation must flag"
 );
 assert_eq!(
 count_violations("el.innerHTML += `<i>${userName}</i>`;").len(),
 1,
 "compound innerHTML += template interpolation must flag"
 );
 // Escaped / static appends pass.
 assert!(count_violations("el.innerHTML += '<b>' + escapeHtml(userName) + '</b>';").is_empty());
 assert!(count_violations("el.innerHTML += '<hr>';").is_empty());
}

#[test]
fn xss_lint_flags_multi_line_inner_html_assignment() {
 // Operand on a continuation line: the sink line itself ends with `+`.
 let source = "el.innerHTML = '<div>' +\n  userData +\n  '</div>';";
 let violations = count_violations(source);
 assert_eq!(
 violations.len(),
 1,
 "dynamic operand on a continuation line must flag: {violations:?}"
 );
 assert!(
 violations[0].contains("fixture.html:1"),
 "violation is reported on the sink line: {}",
 violations[0]
 );
 // Multi-line with every dynamic operand escaped passes.
 assert!(count_violations(
 "el.innerHTML = '<div>' +\n  escapeHtml(userData) +\n  '</div>';"
 )
 .is_empty());
 // Multi-line static-only concatenation passes.
 assert!(count_violations("el.innerHTML = '<div>' +\n  '<span>ok</span>';").is_empty());
 // Reviewed marker on the sink line or right above still suppresses a
 // multi-line sink.
 assert!(
 count_violations("/* xss-audit: reviewed */\nel.innerHTML = '<div>' +\n  userData;")
 .is_empty()
 );
 assert!(count_violations(
 "el.innerHTML = '<div>' + /* xss-audit: reviewed */\n  userData;"
 )
 .is_empty());
 // A trailing `// ...` comment cannot fake a continuation: the sink line
 // is static and the next line is an unrelated statement.
 assert!(count_violations("el.innerHTML = '<div>' // +\nuserData;").is_empty());
 // A `// ...` comment on a real continuation line cannot hide a raw
 // operand from the escape check.
 assert_eq!(
 count_violations("el.innerHTML = '<div>' + // esc(x)\n  userData;")
 .len(),
 1,
 "commented escape call must not silence a multi-line sink"
 );
}

#[test]
fn xss_lint_flags_document_write_with_dynamic_operand() {
 let violations = count_violations("document.write('<b>' + userInput + '</b>');");
 assert_eq!(
 violations.len(),
 1,
 "document.write with a dynamic argument must flag: {violations:?}"
 );
 assert!(
 violations[0].contains("fixture.html:1"),
 "{}",
 violations[0]
 );
 assert_eq!(
 count_violations("document.writeln(userData);").len(),
 1,
 "document.writeln with a dynamic argument must flag"
 );
 // Static / escaped writes pass.
 assert!(count_violations("document.write('<b>ok</b>');").is_empty());
 assert!(count_violations("document.write(escapeHtml(userInput));").is_empty());
}

#[test]
fn xss_lint_flags_location_hash_and_href_writes() {
 let violations = count_violations("window.location.hash = 'tab-' + pageId;");
 assert_eq!(
 violations.len(),
 1,
 "dynamic location.hash write must flag: {violations:?}"
 );
 assert!(
 violations[0].contains("fixture.html:1"),
 "{}",
 violations[0]
 );
 assert_eq!(
 count_violations("location.href = redirectUrl;").len(),
 1,
 "dynamic location.href write must flag"
 );
 // Escaped / static navigation writes pass.
 assert!(count_violations("window.location.hash = '#' + escapeHtml(pageId);").is_empty());
 assert!(count_violations("location.href = '/admin';").is_empty());
 // Reads and comparisons are not writes: the SPA reads
 // `window.location.hash` to restore the active tab.
 assert!(count_violations("var h = (window.location.hash || '').replace(/^#/, '');").is_empty());
 assert!(count_violations("if (window.location.href == expected) { return; }").is_empty());
 // Plain anchor `a.href` writes are not location navigation sinks.
 assert!(count_violations("a.href = URL.createObjectURL(blob);").is_empty());
}

#[test]
fn xss_lint_accepts_fully_escaped_and_static_lines() {
 // Fully-escaped concatenation passes.
    assert!(count_violations("el.innerHTML = '<b>' + escapeHtml(userName) + '</b>';").is_empty());
    // Fully-escaped template interpolation passes.
    assert!(count_violations("el.innerHTML = `<b>${esc(userName)}</b>`;").is_empty());
    // Static literal only passes.
    assert!(count_violations("el.innerHTML = '<span>ok</span>';").is_empty());
    // Trailing comment is stripped: an escape call in a comment alone must
    // NOT silence a raw operand.
    assert_eq!(
        count_violations("el.innerHTML = raw; // esc(x)").len(),
        1,
        "escape call in a comment must not silence a sink"
    );
    // Reviewed marker still suppresses.
    assert!(count_violations("el.innerHTML = raw; /* xss-audit: reviewed */").is_empty());
}
