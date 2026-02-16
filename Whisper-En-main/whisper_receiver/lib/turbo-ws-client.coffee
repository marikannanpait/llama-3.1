Promise = require 'bluebird'
assert = require 'assert'
_ = require 'lodash'

AlienLogger = require 'alien-utils/logger'
AuthSuperagent = require 'alien-utils/auth-superagent'
AlienWsClient = require 'alien-utils/ws-client'
reconnect = require 'alien-utils/ws-reconnect'
heartbeat = require 'alien-utils/ws-heartbeat'
once = require 'alien-utils/once'

login = require './promise-login'

class TurboWsClientPlugin
  constructor: (@config) ->
    assert _.isInteger(@config.server_id), 'server_id is integer'
    assert _.isString(@config.node_type), 'node_type is string'
    assert _.isInteger(@config.max_sessions), 'max_sessions is integer'
    assert _.isString(@config.login_pkt_type), 'login_pkt_type is string'
    assert _.isString(@config.server?.url), 'server.url is string'
    assert _.isString(@config.server.token), 'server.token is string'
    null

  start: ->
    assert _.isFunction(@debug), 'decorated with logger'

    @active = true
    @_setupWs()
    @resetWatchdog()

    null

  stop: ->
    @active = false
    @clearWatchdog()
    @_teardownWs()
    null

  reset: ->
    @stop()
    @start()

  _setupWs: ->
    server_base_http = @config.server.url
    assert _.isString(server_base_http), 'server url is string'
    server_base_ws = server_base_http.replace /^http/, 'ws'

    @ua = new AuthSuperagent =>
      login server_base_http, @config.server.token

    ws = reconnect new AlienWsClient
    unless ws.logger?
      ws_logger = new AlienLogger 'server-ws'
      ws_logger.decorate ws

    self = @
    wrapWsCallback = (name, callback) ->
      assert _.isString(name), 'name is string'
      assert _.isFunction(callback), "#{name} callback is function"

      ->
        try
          if ws == self.ws
            self.debug name, arguments[0]
            callback.apply self, arguments
          else
            self.debug "[stale] #{name}"
        catch error
          self.error "#{name}: #{error}", error
        null

    ws.addMessageTypes
      server: wrapWsCallback 'onServer', @_onServer
    @_ws_kill = once.install ws, _.mapValues
        wsOpen: @_onWsOpen
        # event: (msg) @_onEvent
        heartbeat: @_onHeartbeat
      ,
        (cb, event) -> wrapWsCallback event, cb
    p = once.promiseSimple ws,
      type_server: true
      error: 'reject'

    @ws = ws
    @ws.connect =>
      @ua.promiseAuthToken()
         .then (token) ->
           "#{server_base_ws}/realtime?auth=#{token}"

    heartbeat ws, 60e3, 17e3 # TODO config

    p

  _teardownWs: ->
    if @ws?
      @_ws_kill()
      @ws.removeMessageType 'server'
      @ws.terminate()
      @ws = @_ws_kill = null
    null

  _getNodeIndex: ->
    unless @node_index?
      node_index = @config.node_index ? @config.server_id
      assert _.isInteger(node_index), 'node_index is integer'
      @node_index = node_index
    @node_index

  _onWsOpen: ->
    @ws.sendHeartbeat()
    null

  _onServer: (msg) ->
    if _.isObject msg?.features
      @server_welcome = msg
      @server_features = msg.features

      assert _.isString(msg.wsId), 'wsId received is string'
      @server_ws_id = msg.wsId

    pkt = _.defaultsDeep
        type: @config.login_pkt_type
        data:
          node_type: @config.node_type
          node_index: @_getNodeIndex()
          max_sessions: @config.max_sessions
      ,
        @config.login_extras
    @ws.emit 'type_server', pkt
    @debug 'Server handshake', pkt
    @ws.sendJSON pkt

    null

  _onHeartbeat: ->
    @resetWatchdog()
    null

  clearWatchdog: ->
    if @_watchdog?
      clearTimeout @_watchdog
      @_watchdog = null
    null

  resetWatchdog: ->
    @clearWatchdog()
    @_watchdog = setTimeout =>
        if @active
          @warn 'Watchdog timer, exiting.'
          process.exit 1
        null
      , 120e3
    null

module.exports = TurboWsClientPlugin
