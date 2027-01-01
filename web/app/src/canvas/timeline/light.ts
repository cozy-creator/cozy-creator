import { useEffect, useMemo } from "react"
import { lightCopy } from "../../api/thumbs"
import { useConnection } from "../../app/Connection"
import { useCanvasStore } from "../context"
import { onlyHere } from "../pageFiles"
import { isStill, type Layout } from "./model"
import type { Preview } from "./Preview"

/** Has `preview` play a light copy of each video in `layout` that a browser plays badly, once Calcifer has made it (cl-1948). */
export function useLightCopies(preview: Preview, layout: Layout) {
  const { client } = useConnection()
  const { projectId } = useCanvasStore()
  const files = useMemo(() => {
    const videos = layout.placed.flatMap(({ clip }) => (clip.sha256 && clip.path && !clip.missing && !isStill(clip) && !onlyHere(clip.sha256) ? [`${clip.sha256} ${clip.path}`] : []))
    return [...new Set(videos)].sort().join("\n")
  }, [layout])
  useEffect(() => {
    if (!projectId || !files) return
    const stops = files.split("\n").map((file) => {
      const [sha256, path] = [file.slice(0, file.indexOf(" ")), file.slice(file.indexOf(" ") + 1)]
      const address = client.light(projectId, sha256)
      return lightCopy(client.transport, projectId, sha256, address, (said) => preview.lighten(path, said === "itself" ? undefined : said === "light" ? address : null))
    })
    return () => stops.forEach((stop) => stop())
  }, [client, projectId, preview, files])
}
