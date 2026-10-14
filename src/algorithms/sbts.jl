module SBTS
using Random


struct RunSettings
    M
    initF
    maxIter
    fitF
    logging
end


function build_potential(N, M, D, Sol)
    P = zeros(N)

    for i in 1:N
        for j in 1:M
            P[i] += D[i, Sol[j]]
        end
    end

    P, minimum(P[Sol])
end

function swap_update_potential!(P, D, N, u, v)
    # u will be out of S, v will be entered into S
    for i in 1:N
        if i == u
            P[i] += D[i, v]
        elseif i == v
            P[i] -= D[i, u]
        else
            P[i] += D[i, v] - D[i, u]
        end
    end

    P
end


function sbts(D, runS::RunSettings)

    logs = []
    # Random initialization
    N, _ = size(D)
    M = runS.M

    tabus = Set()

    # Uses GA initialization, but only the first individual
    Sol = runS.initF(1, M, D)[1]
    NSol = setdiff(collect(1:N), Sol)

    NM = N - M


    P, f_best = build_potential(N, M, D, Sol)

    best_s = deepcopy(Sol)
    best_ns = deepcopy(NSol)
    best_p = deepcopy(P)

    iter = 0

    while iter < runS.maxIter
        @show iter, f_best

        best_fc = -9999999.0
        best_list = []

        # Sort solution and possible changes by potential
        Sol = Sol[sortperm(P[Sol])]
        NSol = NSol[sortperm(P[NSol])]

        # a) Evaluationg the neighborhood
        # Check the worst 30% of nodes within the solution
        for x in Int(floor(0.3*M)+1):-1:1
            # Compare them against the best 30% of nodes not in the solution
            for y in Int(floor(0.7*NM)):NM

                # Calculate the MaxMinSum with swapping Sol[x] with NSol[y]
                f_c = min(
                    minimum([P[Sol[i]] - D[Sol[i], Sol[x]] + D[Sol[i], NSol[y]] for i in 1:(x-1)], init=9999999),
                    P[NSol[y]] - D[NSol[y], Sol[x]],
                    minimum([P[Sol[i]] - D[Sol[i], Sol[x]] + D[Sol[i], NSol[y]] for i in (x+1):M], init=9999999)
                )

                # Verify if the solution is in the tabu list if it is we ignore it
                tSol = copy(Sol)
                tSol[x] = NSol[y]
                if !(tSol in tabus)
                    if f_c > best_fc
                        best_fc = f_c
                        best_list = [(x, y)]
                    elseif f_c == best_fc && length(best_list) < 50
                        push!(best_list, (x, y))
                    end
                end
            end
        end

        f = best_fc

        u, v = rand(best_list)

        swap_update_potential!(P, D, N, Sol[u], NSol[v])

        tmp = Sol[u]
        Sol[u] = NSol[v]
        NSol[v] = tmp
        push!(tabus, copy(Sol))



        if f > f_best
            f_best = f
            best_s = deepcopy(Sol)
            best_ns = deepcopy(NSol)
            best_p = deepcopy(P)
        end

        if logging
            push!(logs, (f, f_best, copy(Sol), collect(tabus)))
        end

        iter += 1
    end

    best_s, minimum(runS.fitF(best_s, D)), logs
end
end