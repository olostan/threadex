//! TeleZip V4: Lexical AST Query Parser (Elasticsearch / Lucene Grammar).
//!
//! Parses complex search syntax:
//! - Exact Phrases: `"air defense"`, `"donald trump"`, `"атака дронів"`
//! - Negation / Exclusion: `-crypto`, `NOT spam`, `-scam`
//! - Boolean Grouping: `(drones OR missiles) AND (kyiv OR odesa)`
//! - Prefixes / Wildcards: `крипт*`, `front*`

use crate::{TERM_MAX_BYTES, extract_stems};

#[derive(Debug, Clone, PartialEq)]
pub enum QueryNode {
    /// Single term / stem
    Term([u8; TERM_MAX_BYTES], String),
    /// Exact quoted phrase requiring verbatim substring match
    Phrase(String, Vec<[u8; TERM_MAX_BYTES]>),
    /// Wildcard prefix (e.g. крипт*)
    Prefix(Vec<u8>, String),
    /// Conjunction (AND)
    And(Vec<QueryNode>),
    /// Disjunction (OR)
    Or(Vec<QueryNode>),
    /// Negation (NOT / -)
    Not(Box<QueryNode>),
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Word(String),
    Phrase(String),
    Prefix(String),
    And,
    Or,
    Not,
    LParen,
    RParen,
}

pub struct QueryParser;

impl QueryParser {
    pub fn parse(query_str: &str) -> (QueryNode, String) {
        let tokens = Self::tokenize(query_str);
        let mut idx = 0;
        let ast = Self::parse_expression(&tokens, &mut idx);

        // Also extract clean text representation for neural semantic embedding
        let semantic_clean = Self::extract_semantic_text(query_str);

        (ast, semantic_clean)
    }

    fn tokenize(input: &str) -> Vec<Token> {
        let mut tokens = Vec::new();
        let chars: Vec<char> = input.chars().collect();
        let len = chars.len();
        let mut i = 0;

        while i < len {
            let c = chars[i];

            if c.is_whitespace() {
                i += 1;
                continue;
            }

            // Quoted phrase
            if c == '"' {
                i += 1;
                let start = i;
                while i < len && chars[i] != '"' {
                    i += 1;
                }
                let phrase: String = chars[start..i].iter().collect();
                if i < len && chars[i] == '"' {
                    i += 1;
                }
                if !phrase.trim().is_empty() {
                    tokens.push(Token::Phrase(phrase.trim().to_string()));
                }
                continue;
            }

            // Parentheses
            if c == '(' {
                tokens.push(Token::LParen);
                i += 1;
                continue;
            }
            if c == ')' {
                tokens.push(Token::RParen);
                i += 1;
                continue;
            }

            // Negation operator '-'
            if c == '-' && i + 1 < len && !chars[i + 1].is_whitespace() {
                tokens.push(Token::Not);
                i += 1;
                continue;
            }

            // Word or Keyword
            let start = i;
            while i < len && !chars[i].is_whitespace() && chars[i] != '(' && chars[i] != ')' && chars[i] != '"' {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();

            if word.eq_ignore_ascii_case("AND") || word == "&&" {
                tokens.push(Token::And);
            } else if word.eq_ignore_ascii_case("OR") || word == "||" {
                tokens.push(Token::Or);
            } else if word.eq_ignore_ascii_case("NOT") || word == "!" {
                tokens.push(Token::Not);
            } else if word.ends_with('*') && word.len() > 1 {
                let p = word[..word.len() - 1].to_lowercase();
                tokens.push(Token::Prefix(p));
            } else {
                tokens.push(Token::Word(word));
            }
        }

        tokens
    }

    fn parse_expression(tokens: &[Token], idx: &mut usize) -> QueryNode {
        Self::parse_or(tokens, idx)
    }

    fn parse_or(tokens: &[Token], idx: &mut usize) -> QueryNode {
        let mut nodes = vec![Self::parse_and(tokens, idx)];

        while *idx < tokens.len() {
            if let Some(Token::Or) = tokens.get(*idx) {
                *idx += 1;
                nodes.push(Self::parse_and(tokens, idx));
            } else {
                break;
            }
        }

        if nodes.len() == 1 {
            nodes.pop().unwrap()
        } else {
            QueryNode::Or(nodes)
        }
    }

    fn parse_and(tokens: &[Token], idx: &mut usize) -> QueryNode {
        let mut nodes = vec![Self::parse_not(tokens, idx)];

        while *idx < tokens.len() {
            match tokens.get(*idx) {
                Some(Token::And) => {
                    *idx += 1;
                    nodes.push(Self::parse_not(tokens, idx));
                }
                Some(Token::Or) | Some(Token::RParen) | None => {
                    break;
                }
                _ => {
                    // Implicit AND for adjacent terms: e.g. "kyiv drone"
                    nodes.push(Self::parse_not(tokens, idx));
                }
            }
        }

        if nodes.len() == 1 {
            nodes.pop().unwrap()
        } else {
            QueryNode::And(nodes)
        }
    }

    fn parse_not(tokens: &[Token], idx: &mut usize) -> QueryNode {
        if let Some(Token::Not) = tokens.get(*idx) {
            *idx += 1;
            let target = Self::parse_primary(tokens, idx);
            QueryNode::Not(Box::new(target))
        } else {
            Self::parse_primary(tokens, idx)
        }
    }

    fn parse_primary(tokens: &[Token], idx: &mut usize) -> QueryNode {
        if *idx >= tokens.len() {
            return QueryNode::And(Vec::new());
        }

        match &tokens[*idx] {
            Token::LParen => {
                *idx += 1;
                let expr = Self::parse_expression(tokens, idx);
                if *idx < tokens.len() && tokens[*idx] == Token::RParen {
                    *idx += 1;
                }
                expr
            }
            Token::Phrase(p) => {
                let phrase_str = p.clone();
                *idx += 1;
                let stems = extract_stems(&phrase_str);
                QueryNode::Phrase(phrase_str, stems)
            }
            Token::Prefix(p) => {
                let prefix_str = p.clone();
                *idx += 1;
                QueryNode::Prefix(prefix_str.as_bytes().to_vec(), prefix_str)
            }
            Token::Word(w) => {
                let word_str = w.clone();
                *idx += 1;
                let stems = extract_stems(&word_str);
                if let Some(&first_stem) = stems.first() {
                    QueryNode::Term(first_stem, word_str)
                } else {
                    let mut b = [0u8; TERM_MAX_BYTES];
                    let wb = word_str.as_bytes();
                    let len = wb.len().min(TERM_MAX_BYTES);
                    b[..len].copy_from_slice(&wb[..len]);
                    QueryNode::Term(b, word_str)
                }
            }
            _ => {
                *idx += 1;
                QueryNode::And(Vec::new())
            }
        }
    }

    /// Strips operators, quotes, and negatives to produce clean natural language text for embedding models.
    fn extract_semantic_text(query: &str) -> String {
        let mut words = Vec::new();
        let tokens = Self::tokenize(query);
        let mut skip_next = false;

        for tok in tokens {
            if skip_next {
                skip_next = false;
                continue;
            }
            match tok {
                Token::Not => {
                    skip_next = true; // Skip negative term from semantic vector
                }
                Token::Word(w) => {
                    words.push(w);
                }
                Token::Phrase(p) => {
                    words.push(p);
                }
                Token::Prefix(p) => {
                    words.push(p);
                }
                _ => {}
            }
        }

        words.join(" ")
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_complex_query_parsing() {
        let q = "(drones OR missiles) AND \"odesa port\" -crypto";
        let (ast, clean_semantic) = QueryParser::parse(q);

        println!("AST: {:#?}", ast);
        println!("Clean Semantic: {}", clean_semantic);

        assert_eq!(clean_semantic, "drones missiles odesa port");

        match ast {
            QueryNode::And(nodes) => {
                assert_eq!(nodes.len(), 3);
                // Node 0: Or(drones, missiles)
                // Node 1: Phrase("odesa port")
                // Node 2: Not(Term(crypto))
            }
            _ => panic!("Expected And root node"),
        }
    }
}
