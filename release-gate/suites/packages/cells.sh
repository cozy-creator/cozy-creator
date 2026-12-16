# Suite `packages`: built-in first-party packages exercised by the unified Rust `cozy` + Strassen candidate.
# Runs what `--only` names (plus the SDXL smoke), or all built-in `PRODUCTS` when `--only` is empty.
want=" sdxl $(tr , ' ' <<< "$ONLY") "
if [ -z "$ONLY" ]; then
  for p in "${PRODUCTS[@]}"; do product "$p"; done
else
  for p in "${PRODUCTS[@]}"; do [[ $want != *" $p "* ]] || product "$p"; done
  for p in $want; do [ -z "$p" ] || [[ " ${PRODUCTS[*]} " == *" $p "* ]] || log "packages: $p has no product cells"; done
fi
