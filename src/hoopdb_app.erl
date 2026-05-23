%%%-------------------------------------------------------------------
%% @doc hoopdb public API
%% @end
%%%-------------------------------------------------------------------

-module(hoopdb_app).

-behaviour(application).

-export([start/2, stop/1]).

start(_StartType, _StartArgs) ->
    hoopdb_sup:start_link().

stop(_State) ->
    ok.

%% internal functions
