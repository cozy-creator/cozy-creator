import { marked, type Token, type Tokens } from "marked"
import { memo, type ReactNode, useMemo } from "react"
import { CopyButton } from "./Copyable"
import "./Markdown.css"

/** A model's words as it means them, headings, lists, tables and code. Nothing in them is HTML here, and a picture they name is never
 *  fetched: only its words are shown. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  const tokens = useMemo(() => marked.lexer(text, { ...marked.defaults, breaks: true }), [text])
  return <div className="md">{tokens.map(block)}</div>
})

const inline = (tokens: Token[] | undefined, text = ""): ReactNode => tokens?.map(span) ?? text

function span(token: Token, key: number): ReactNode {
  switch (token.type) {
    case "strong":
      return <strong key={key}>{inline(token.tokens)}</strong>
    case "em":
      return <em key={key}>{inline(token.tokens)}</em>
    case "del":
      return <del key={key}>{inline(token.tokens)}</del>
    case "codespan":
      return <code key={key}>{token.text}</code>
    case "br":
      return <br key={key} />
    case "link":
      return /^https?:/i.test(token.href) ? <a key={key} href={token.href} title={token.href} target="_blank" rel="noreferrer noopener">{inline(token.tokens)}</a> : <span key={key}>{inline(token.tokens)}</span>
    case "text":
      return token.tokens ? <span key={key}>{inline(token.tokens)}</span> : token.text
    case "escape":
    case "image":
      return token.text
    case "checkbox":
      return null
    default:
      return token.raw
  }
}

function block(token: Token, key: number): ReactNode {
  switch (token.type) {
    case "space":
    case "def":
    case "checkbox":
      return null
    case "heading": {
      const Heading = `h${Math.min(6, token.depth + 2)}` as "h3"
      return <Heading key={key}>{inline(token.tokens)}</Heading>
    }
    case "paragraph":
      return <p key={key}>{inline(token.tokens)}</p>
    case "code":
      return (
        <div key={key} className="md-code">
          <div className="md-code-head"><span>{token.lang}</span><CopyButton text={token.text} title="Copy code" /></div>
          <pre><code>{token.text}</code></pre>
        </div>
      )
    case "blockquote":
      return <blockquote key={key}>{token.tokens?.map(block)}</blockquote>
    case "list": {
      const list = token as Tokens.List
      const items = list.items.map((item, at) => (
        <li key={at} className={item.task ? "md-task" : undefined}>
          {item.task && <input type="checkbox" checked={Boolean(item.checked)} readOnly tabIndex={-1} />}
          {item.tokens.map(block)}
        </li>
      ))
      return list.ordered ? <ol key={key} start={Number(list.start) || 1}>{items}</ol> : <ul key={key}>{items}</ul>
    }
    case "table": {
      const table = token as Tokens.Table
      const cells = (row: Tokens.TableCell[], Cell: "th" | "td") => row.map((cell, at) => <Cell key={at} data-align={cell.align ?? undefined}>{inline(cell.tokens)}</Cell>)
      return (
        <div key={key} className="md-table">
          <table>
            <thead><tr>{cells(table.header, "th")}</tr></thead>
            <tbody>{table.rows.map((row, at) => <tr key={at}>{cells(row, "td")}</tr>)}</tbody>
          </table>
        </div>
      )
    }
    case "hr":
      return <hr key={key} />
    case "text":
      return <span key={key}>{inline(token.tokens, token.text)}</span>
    default:
      return <p key={key}>{token.raw}</p>
  }
}
