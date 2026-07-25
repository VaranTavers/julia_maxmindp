function furthestFromNRandomCrossover(left, right, minDists, partFitF=DispersionProblems.calculateSumdp, preselect=5)

    center = Set(left)
    for p in right
        push!(center, p)
    end

    center = shuffle(collect(center))

    selected = copy(center[1:preselect])
    res = center[(preselect+1):end]
    scoresRes = collect(map(x -> partFitF(x, selected, minDists), res))
    resIdsSorted = sortperm(scoresRes, rev=true)

    append!(selected, res[resIdsSorted[1:(length(left)-preselect)]])


    selected
end
