# Swap the worst performing from IN with the best from OUT
function bad_roulette_to_random(n, v, min_dists, partFitF=DispersionProblems.calculateSumdpm, repeat=3, powF=2)
    for _ in 1:repeat
        sumDps = [partFitF(x, v, min_dists)^powF for x in v]

        sumDps = (maximum(sumDps) + 1) .- sumDps

        sumDps ./= sum(sumDps)

        toChange = sample(sumDps)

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
