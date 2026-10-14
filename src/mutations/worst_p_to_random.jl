# Swap the worst performing from IN with the best from OUT
function worst_p_to_random(n, v, min_dists, partFitF=DispersionProblems.calculateSumdp, repeat=1)
    for _ in 1:repeat
        sumDps = [partFitF(x, v, min_dists) for x in v]

        sumDpsPercent = sumDps ./ sum(sumDps)

        influenceMat = [min_dists[v[toChange], v[i]] / sumDps[i] for i in eachindex(v), toChange in eachindex(v)]

        avgInfluence = sum(influenceMat, dims=2) ./ length(v) .* sumDpsPercent

        toChange = argmax(avgInfluence)

        new = rand(1:n)
        i = 1
        while new ∈ v && i < 100
            new = rand(1:n)
        end

        if i == 100
            return v
        end

        v[toChange] = new

    end

    v
end
