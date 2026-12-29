import { keepPreviousData, useInfiniteQuery, type QueryKey } from "@tanstack/react-query"
import { useMemo } from "react"

export interface OffsetListOptions<TPage, TItem> {
  queryKey: QueryKey
  pageSize: number
  fetchPage: (offset: number, signal: AbortSignal) => Promise<TPage>
  itemsOf: (page: TPage) => TItem[]
  remainingOf: (page: TPage, loaded: number) => number
  keyOf: (item: TItem) => string
  /** Advance offset by fixed `pageSize` instead of returned item count (when the server filters rows out of a page). */
  fixedStep?: boolean
  staleTime?: number
}

/** Shared offset-based paged list hook for Hub-backed library drawers (`Models`, `Datasets`, `Packages`). */
export function useOffsetList<TPage, TItem>({
  queryKey,
  pageSize,
  fetchPage,
  itemsOf,
  remainingOf,
  keyOf,
  fixedStep = false,
  staleTime = 60_000,
}: OffsetListOptions<TPage, TItem>) {
  const query = useInfiniteQuery({
    queryKey,
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) => fetchPage(pageParam, signal),
    getNextPageParam: (lastPage, allPages, lastPageParam) => {
      const loaded = allPages.reduce((sum, page) => sum + itemsOf(page).length, 0)
      const remaining = remainingOf(lastPage, loaded)
      if (remaining <= 0) return undefined
      if (fixedStep) return lastPageParam + pageSize
      const step = itemsOf(lastPage).length
      return step > 0 ? lastPageParam + step : undefined
    },
    staleTime,
    placeholderData: keepPreviousData,
  })

  const items = useMemo(() => {
    if (!query.data) return []
    const seen = new Set<string>()
    const out: TItem[] = []
    for (const page of query.data.pages) {
      for (const item of itemsOf(page)) {
        const key = keyOf(item)
        if (seen.has(key)) continue
        seen.add(key)
        out.push(item)
      }
    }
    return out
  }, [query.data])

  const lastPage = query.data?.pages.at(-1)
  const remaining = lastPage ? Math.max(0, remainingOf(lastPage, items.length)) : 0
  const hasMore = Boolean(query.hasNextPage && remaining > 0)

  return {
    items,
    pages: query.data?.pages,
    loaded: Boolean(query.data),
    updating: query.isPlaceholderData,
    error: query.error,
    remaining,
    hasMore,
    loadingMore: query.isFetchingNextPage,
    loadMore: () => {
      if (query.hasNextPage && !query.isFetchingNextPage) void query.fetchNextPage()
    },
  }
}
