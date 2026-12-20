# Swap the worst performing from IN with the best from OUT
function worst_to_random(n, v, min_dists, partFitF=DispersionProblems.calculateSumdp, repeat=3)
    v2 = copy(v)
    for _ in 1:repeat
        sumDps = [partFitF(x, v2, min_dists) for x in v2]

        toChange = argmin(sumDps)

        new = rand(1:n)
        i = 1
        while new ∈ v2 && i < 100
            new = rand(1:n)
            i += 1
        end

        if i == 100
            return v2
        end

        v2[toChange] = new

    end

    v2
end
