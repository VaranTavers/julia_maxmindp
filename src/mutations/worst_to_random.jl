# Swap the worst performing from IN with the best from OUT
function worst_to_random(n, v, min_dists, partFitF=DispersionProblems.calculateSumdp, repeat=3)
    for _ in 1:repeat
        sumDps = [partFitF(x, v, min_dists) for x in v]

        toChange = argmin(sumDps)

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
