import { useQuery } from "@tanstack/react-query"
import { useConnection } from "../app/Connection"
import type { NodeRecord } from "./CanvasStore"
import { onlyHere } from "./pageFiles"
import { useCanvasStore } from "./context"

/** Resolve auxiliary files from the same project's version history. */
export function useAssetVersions(name: string, view: NodeRecord, sha256: string | undefined, enabled: boolean) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const servedName = store.servedName(name)
  return useQuery({
    queryKey: [
      "asset-versions",
      store.projectId,
      servedName,
      view.asset?.versions ?? 0,
      view.asset?.version ?? 0,
      sha256 ?? "",
    ],
    queryFn: ({ signal }) => client.asset(store.projectId!, servedName, signal),
    enabled: Boolean(enabled && store.projectId && !onlyHere(view.asset?.sha256)),
    staleTime: 30_000,
    retry: false,
  })
}
