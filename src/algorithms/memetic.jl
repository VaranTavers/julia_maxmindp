module Memetic

using Graphs
using DataFrames
using CSV
using SimpleWeightedGraphs
using Folds
using ConcurrentCollections
using ..DispersionProblems
using Base.Iterators
using Random
using Statistics

struct ACOSettings
    α::Real
    β::Real
    number_of_ants::Integer
    ρ::Real
    ϵ::Real
    starting_pheromone_ammount::Real
    ACOSettings() = new(1, 1, 50, 0.7, 0.3, 1)
    ACOSettings(α, β, n_a, ρ, ϵ, start_ph) = new(α, β, n_a, ρ, ϵ, start_ph)
end


struct GeneticSettings
    populationSize::Integer
    mutationRate::Float64
    crossoverRate::Float64
    elitRate::Float64
    crossoverAlg::Function
    crossoverSelAlg::Function
    mutationAlg::Function
    initAlg::Function
end


struct RunSettings
    k::Int
    fitF::Function
    partFitF::Function
    numberOfIterations::Integer
end

# Get chosen point
function get_chosen_point_row(row, i, r)
    if maximum(row) == 0
        @show row
        return i
    end

    findfirst(row .> r)
end

function get_chosen_point(pM, i, r)
    get_chosen_point_row(pM[i, :], i, r)
end



# Constructs a new solution in the form of a list of nodes visited: [1, 2, 3] 
function generate_s(k, pM, pS)
    s = zeros(Int32, k)
    n, _ = size(pM)
    visited = [false for _ ∈ 1:n]


    s[1] = get_chosen_point_row(pS, 1, rand())
    visited[s[1]] = true
    i = 1
    while i < k
        j = 0
        res = s[1]
        while visited[res] && j < 100
            res = get_chosen_point(pM, s[i], rand())
            j += 1
        end
        # Stuck between a rock and a hard place
        if j == 100
            # @show "stuck"
            # @show visited
            # @show s
            return nothing
        end

        # Append to solution
        s[i+1] = res
        visited[res] = true
        i += 1
    end

    s
end



function ACO_test(vars::ACOSettings, runS::RunSettings, η, τ, τ_start, adj_mat; use_folds=true)


    sgb = [i for i ∈ 1:runS.k]
    sgb_val = -1000
    τ_max = vars.starting_pheromone_ammount
    τ_min = 0

    lastS = []


    #@show runS.start_p, runS.end_p
    # While termination condition not met
    for i ∈ 1:runS.numberOfIterations
        #@show i
        #@time 
        begin
            # Precomputing this
            η_d_sq = η .^ vars.β


            # Construct new solution S
            # Precomputing the probabilities results in a 2s time improvement.
            probM = τ .^ vars.α .* η_d_sq
            #probM = [τ[i, j] ^ vars.α * η[i, j] ^ vars.β for i in 1:n, j in 1:n]
            probM ./= sum(probM, dims=2)
            probM = cumsum(probM, dims=2)

            probS = τ_start
            probS ./= sum(probS)
            probS = cumsum(probS)

            S = []
            if use_folds
                S = Folds.map(
                    x -> generate_s(runS.k, probM, probS),
                    1:vars.number_of_ants,
                )
            else
                S = collect(map(
                    x -> generate_s(runS.k, probM, probS),
                    1:vars.number_of_ants,
                ))
            end

            lastS = deepcopy(S)

            #@show length(unique(sort(sort.(S)))) / length(S)
            fitness = collect(map(x -> runS.fitF(x, adj_mat), S)) # ; fitnessCache

            # Update iteration best
            maxIndex = argmax(fitness)
            (sib, sib_val) = (deepcopy(S[maxIndex]), fitness[maxIndex])
            if sib_val > sgb_val && sib !== nothing
                sgb_val = copy(sib_val)
                sgb = copy(sib)

                # Compute pheromone trail limits
                τ_max = (sgb_val + 1) / (1 - vars.ρ)
                τ_min = vars.ϵ * τ_max

            elseif sib === nothing
                @show sib_val, sgb_val
            end

            # Update pheromone trails
            # TODO: test with matrix sum
            τ .*= (1 - vars.ρ)
            τ_start .*= (1 - vars.ρ)

            if sib !== nothing
                τ_start[sib[1]] += sib_val
            end

            for (sol, fit) in zip(S, fitness)
                for (s, e) in zip(sib, filter(x -> x > 0, sol[2:end]))
                    τ[s, e] += fit
                    τ[e, s] += fit
                end
            end

            τ = min.(τ, τ_max)
            τ = max.(τ, τ_min)

            τ_start = min.(τ_start, τ_max)
            τ_start = max.(τ_start, τ_min)

        end
    end

    #@show τ
    sgb, sgb_val, lastS, τ
end

function GaToAco(vars::ACOSettings, runS::RunSettings, τ_old, population, adj_mat; use_folds=true)
    n, _ = size(adj_mat)
    τ = deepcopy(τ_old)
    τ_start = ones(n)
    η = zeros(size(adj_mat))

    for p in population
        for (i, x1) in enumerate(p)
            τ_start[x1] += 1
            for x2 in p[(i+1):end]
                if x1 != x2
                    η[x1, x2] += 1
                end
            end
        end
    end

    τ_start = τ_start ./ sum(τ_start) * vars.starting_pheromone_ammount
    η .+= 1
    η ./= maximum(η)
    η = 1 .- η
    η .*= adj_mat ./ maximum(adj_mat)

    ACO_test(vars, runS, η, τ, τ_start, adj_mat; use_folds=use_folds)
end

function maxmindp_genetic(
    runS::RunSettings,
    gaS::GeneticSettings,
    minDists,
    initPop=[]
)
    # Initializing values and functions for later use
    n, _ = size(minDists)
    stats = zeros((n, runS.numberOfIterations))
    avgFit = zeros((n, runS.numberOfIterations))
    numberOfPoints, _ = size(minDists)
    calcFitness(x) = maximum(runS.fitF(x, minDists))
    runMutation(x) =
        rand() < gaS.mutationRate ? gaS.mutationAlg(numberOfPoints, x, minDists, runS.partFitF) : x
    runCrossover(left, right) = gaS.crossoverAlg(left, right, minDists, runS.partFitF)

    chromosomes = []
    if length(initPop) == 0
        chromosomes = gaS.initAlg(gaS.populationSize, runS.k, minDists)
    else
        chromosomes = deepcopy(initPop)
    end

    # Initializing global maximum as one of the given chromosome
    maxVal = calcFitness(chromosomes[1])
    maxVec = copy(chromosomes[1])


    fitness = collect(map(calcFitness, chromosomes))
    for i = 1:runS.numberOfIterations
        # Creating p_c% new individuals with the crossover
        # operator, choosing parents based on fitness.
        newChromosomes = [
            gaS.crossoverSelAlg(chromosomes, fitness, runCrossover) for
            _ = 1:Int(ceil(gaS.populationSize*gaS.crossoverRate))
        ]
        newFitness = collect(map(calcFitness, newChromosomes)) #TODO: FIX this and test!!!!

        # Add them to the chromosome pool
        append!(chromosomes, newChromosomes)
        append!(fitness, newFitness)

        # Mutating individuals
        chromosomes = collect(map(runMutation, chromosomes))

        # Recalculating fitness for new individuals
        fitness = collect(map(calcFitness, chromosomes))

        # Sorting fitness scores
        fitnessSorted = sortperm(fitness, rev=true)

        fitnessMaxVal = deepcopy(fitness[fitnessSorted[1]])
        fitnessMaxVec = deepcopy(chromosomes[fitnessSorted[1]])


        # Choosing the elit
        elitNumber = Int(ceil(gaS.populationSize * gaS.elitRate))
        elitChromosomes = deepcopy(chromosomes[fitnessSorted[1:elitNumber]])
        elitFitness = copy(fitness[fitnessSorted[1:elitNumber]])

        #=
        # Choosing the rest randomly from the others
        restNumber = gaS.populationSize - elitNumber
        restIds = [rand(fitnessSorted[elitNumber+1:end]) for _ = 1:restNumber]
        restChromosomes = map(x -> copy(chromosomes[x]), restIds)
        restFitness = map(x -> fitness[x], restIds)

        =#

        # Choosing the rest with diversity in mind 
        restNumber = gaS.populationSize - elitNumber
        avgDifferentNodes = [
            mean(
                [length(chromosomes[i]) - count(chromosomes[i] .∈ j) for j in elitChromosomes]
            )
            for i in fitnessSorted[(elitNumber+1):end]
        ]
        sortedAvgDiff = sortperm(avgDifferentNodes, rev=true)
        restIds = fitnessSorted[elitNumber .+ sortedAvgDiff][1:restNumber]
        restChromosomes = map(x -> copy(chromosomes[x]), restIds)
        restFitness = map(x -> fitness[x], restIds)


        chromosomes = vcat(elitChromosomes, restChromosomes)
        fitness = vcat(elitFitness, restFitness)



        if fitnessMaxVal > maxVal
            maxVec = deepcopy(fitnessMaxVec)
            maxVal = deepcopy(fitnessMaxVal)
        end

    end


    maxVec, maxVal, chromosomes
end


function memetic(acoS, gaS, runS, turns, minDists)
    acoRes = []
    maxVec = []
    maxVal = 0

    τ_old = ones(size(minDists)) * acoS.starting_pheromone_ammount

    for _i ∈ 1:turns
        gaMaxVec, gaMaxVal, gaChromosomes = maxmindp_genetic(runS, gaS, minDists, acoRes)

        if gaMaxVal > maxVal
            maxVal = gaMaxVal
            maxVec = deepcopy(gaMaxVec)
        end

        @show gaMaxVal, maxVal

        acoMaxVec, acoMaxVal, acoRes, τ_old = GaToAco(acoS, runS, τ_old, gaChromosomes, minDists)

        if acoMaxVal > maxVal
            maxVal = acoMaxVal
            maxVec = deepcopy(acoMaxVec)
        end

        @show acoMaxVal, maxVal
    end

    maxVec, maxVal
end

end