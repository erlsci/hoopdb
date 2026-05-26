%%%-------------------------------------------------------------------
%%% @doc Placeholder-release smoke tests for the hoopdb application and
%%% its top-level supervisor. Booting the application exercises every
%%% executable line in hoopdb_app and hoopdb_sup.
%%% @end
%%%-------------------------------------------------------------------
-module(hoopdb_app_tests).

-include_lib("eunit/include/eunit.hrl").

app_lifecycle_test_() ->
    {setup,
        fun() ->
            {ok, Started} = application:ensure_all_started(hoopdb),
            Started
        end,
        fun(_) -> ok = application:stop(hoopdb) end, fun(Started) ->
            [
                {"hoopdb is in the started set", ?_assert(lists:member(hoopdb, Started))},
                {"top-level supervisor is registered", ?_assert(is_pid(whereis(hoopdb_sup)))},
                {"supervisor starts with no children",
                    ?_assertEqual([], supervisor:which_children(hoopdb_sup))}
            ]
        end}.

stop_returns_ok_test() ->
    %% hoopdb_app:stop/1 is invoked by the application controller during
    %% application:stop/1; call it directly here so the line is covered
    %% even if the controller path is short-circuited.
    ?assertEqual(ok, hoopdb_app:stop(undefined)).
