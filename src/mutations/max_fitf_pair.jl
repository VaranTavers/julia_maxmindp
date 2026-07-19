# Swap the worst performing from IN with the best from OUT
function mutationMaxFitFPair(n, v, min_dists, numberOfPossibilitiesPerChange=5, partFitF=DispersionProblems.calculateSumdp)
  remaining = shuffle(v)[3:end]

  candidates = shuffle(get_candidates(n, remaining))[1:min(numberOfPossibilitiesPerChange * 2, n - length(remaining))]

  variations = [append!([i, j], remaining) for i in candidates[1:numberOfPossibilitiesPerChange] for j in candidates[numberOfPossibilitiesPerChange+1:end]]

  scores_new = collect(map(x -> minimum([partFitF(y, x, min_dists) for y in x]), variations))

  scores_index_sorted = sortperm(scores_new, rev=true)

  variations[scores_index_sorted[1]]
end
