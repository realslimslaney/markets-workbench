-- Name the browser tab after a page's first heading when the page sets no title.
-- The Markdown pages carry no front matter, because GitHub shows it as a table and the
-- app renders the methodology page as it is. Without this, the tab shows the file name
-- ("getting-started"), which Quarto sets as the page title before filters run.
function Pandoc(doc)
  if doc.meta.title ~= nil then
    return doc
  end
  for _, block in ipairs(doc.blocks) do
    if block.t == "Header" and block.level == 1 then
      doc.meta.pagetitle = pandoc.utils.stringify(block.content)
      return doc
    end
  end
  return doc
end
