crypto = require 'crypto'
_ = require 'lodash'
net = require 'net'
WebSocket = require 'ws'

AlienLogger = require 'alien-utils/logger'
once = require 'alien-utils/once'

TurboWsClient = require './lib/turbo-ws-client.coffee'

# TODO: argv check
port = parseInt(process.argv[2] ? 1456)

retry_timeout = 1e3
upstream_timeout = 15e3
client_timeout = 10e3
runaway_timeout = 600e3
max_retries = 10

logger = AlienLogger.init 'master',
  mode: 'dev'
  path: 'server.log'
  filter_opts:
    max_meta_size: 1e9
    max_meta_entities: 1e9
# logger.level = 'info'

logger.info 'BEGIN'

key = crypto.scryptSync 'aBl4PnfhHW4l4IX5', 'r46+dUJSDb3IwyGjgMOCXUBohVzol3', 24

client_seq = 0

round_robin = 0
upstreams = [
    host: '127.0.0.1'
    port: 8888
  ,
    host: '127.0.0.1'
    port: 8888
]

class BaseConnection
  constructor: (@id, @_client, @_upstream) ->
    (new AlienLogger "Whisper:#{@id}").decorate @
    @debug 'Create'

    @_alive = true
    @_retry = false
    @_retries = 0

    @_socket = new net.Socket
    @_killSocket = once.install @_socket,
      connect: @_onUpstreamConnect
      close: @_onUpstreamClose
      end: @_onUpstreamEnd
      error: @_onUpstreamError
      timeout: @_onUpstreamTimeout
    @_socket.setTimeout upstream_timeout

    @_killClient = once.install @_client,
      close: @_onClientClose
      end: @_onClientEnd
      error: @_onClientError
      timeout: @_onClientTimeout

    @_runaway_timer = setTimeout =>
        @debug 'Runaway timeout'
        @_runaway_timer = null
        @_destroy 'runaway protection'
      ,
        runaway_timeout

    @

  _pipe: ->
    if !@_piped and _.isFunction @_client.pipe
      @_client.pipe(@_decipher).pipe @_socket
      @_socket.pipe(@_cipher).pipe @_client
      @_piped = true
    null

  _unpipe: ->
    if @_piped and _.isFunction @_client.unpipe
      @_client?.unpipe @_decipher
      @_decipher?.unpipe @_socket
      @_socket?.unpipe @_cipher
      @_cipher?.unpipe @_client
      @_piped = false
    null

  _connect: ->
    unless @_socket.connecting
      @debug 'Starting upstream connect'
      @_socket.connect @_upstream.port, @_upstream.host
    null

  start: ->
    if @_retry
      unless @_retry_timer?
        if @_retries < max_retries
          @debug 'Reconnect delay start'
          @_retries++

          @_retry_timer = guard = setTimeout =>
              @debug 'Reconnect delay end'

              @_retry_timer = null if @_retry_timer == guard

              if @_alive
                @_connect()
              else
                @_destroy 'stale reconnect timer'
            ,
              @retry_timeout
        else
          @_destroy 'too many retries'
    else
      @_connect()

    @

  _onUpstreamConnect: =>
    @debug 'onUpstreamConnect'

    if @_alive
      @_retry = false
      @_retries = 0
      @_pipe()
    else
      @_destroy 'stale UpstreamConnect'

    null

  _onUpstreamClose: =>
    @debug 'onUpstreamClose'

    if @_alive
      @_unpipe()
      @_retry = true
      @start()
    else
      @_destroy 'stale UpstreamClose'

    null

  _onUpstreamEnd: =>
    @debug 'onUpstreamEnd'

    if @_alive and @_retry
      @_unpipe()
      @start()
    else
      @_destroy 'stale UpstreamEnd'

    null

  _onUpstreamError: (e) =>
    @debug 'onUpstreamError', e

    if @_alive
      @_unpipe()
      @_retry = true
      @start()
    else
      @_destory 'stale UpstreamError'

    null

  _onUpstreamTimeout: =>
    @debug 'onUpstreamTimeout'

    if @_alive
      @_unpipe()
      @_retry = true
      @start()
    else
      @_destroy 'stale UpstreamTimeout'

    null

  _onClientClose: =>
    @debug 'ClientClose'
    @_destroy 'ClientClose'

  _onClientEnd: =>
    @debug 'ClientEnd'
    @_destroy 'ClientEnd'

  _onClientError: (error) =>
    @error 'ClientError', error
    @_destroy 'ClientError'

  _onClientTimeout: =>
    @debug 'ClientTimeout'
    @_destroy 'ClientTimeout'

  _destroy: (reason = "spontenous") ->
    @debug "destroy (#{reason})"

    @_alive = false

    @_unpipe()

    if @_retry_timer?
      clearTimeout @_retry_timer
      @_retry_timer = null

    if @_runaway_timer?
      clearTimeout @_runaway_timer
      @_runaway_timer = null

    if @_killSocket?
      @_killSocket()
      @_killSocket = null

    if @_killClient?
      @_killClient()
      @_killClient = null

    if @_socket?
      @_socket.destroy()
      @_socket = null

    if @_client?
      @_client.destroy?() ? @_client.terminate?()
      @_client = null

    if @_decipher?
      @_decipher.end()
      @_decipher.destroy()
      @_decipher = null

    if @_cipher?
      @_cipher.end()
      @_cipher.destroy()
      @_cipher = null

    null

class RawSocket extends BaseConnection
  constructor: (@id, @_client, @_upstream) ->
    # TODO: proper initialization vector
    @_decipher = crypto.createDecipheriv 'rc4', key, Buffer.alloc 0
    @_decipher.on 'error', (error) =>
      @error 'Decipher error', error
      @_destroy 'decipher error'

    @_cipher = crypto.createCipheriv 'rc4', key, Buffer.alloc 0
    @_cipher.on 'error', (error) =>
      @error 'Cipher error', error
      @_destroy 'cipher error'

    @_client.setTimeout client_timeout
    super

class WsSocket extends BaseConnection
  constructor: (@id, @_client, @_upstream) ->
    logger.debug 'Ws constructor'

    @_client.on 'message', @_onWssMessage
    super

  start: ->
    logger.debug 'Websocket started'
    @_socket.on 'data', @_onSocketData
    super

  _onSocketData: (data) =>
    try
      @_client.send data
    catch error
      throw error

  _onWssMessage: (data) =>
    try
      @_socket.write data
    catch error
      throw error

  _destroy: (reason = "spontenous") ->
    @debug "destroy (#{reason})"
    @_client.removeListener 'message', @_onWssMessage
    super

wss = new WebSocket.Server port: port + 1, ->
  logger.info 'Websocket server listening on', port + 1
  null

wss.on 'connection', (client) ->
  clientId = client_seq++
  clientAddr = "#{client._socket.remoteAddress}:#{client._socket.remotePort}"

  upstream = upstreams[round_robin]

  logger.info 'New Client:',
    id: clientId
    round_robin: round_robin
    from: clientAddr
    to: upstream

  round_robin++
  round_robin = 0 if round_robin >= upstreams.length

  (new WsSocket clientId, client, upstream).start()

  null

server = net.createServer (client) ->
  clientId = client_seq++
  clientAddr = "#{client.remoteAddress}:#{client.remotePort}"

  upstream = upstreams[round_robin]

  logger.info 'New Client:',
    id: clientId
    round_robin: round_robin
    from: clientAddr
    to: upstream

  round_robin++
  round_robin = 0 if round_robin >= upstreams.length

  (new RawSocket clientId, client, upstream).start()

  null

server.on 'error', (e) ->
  logger.error e
  process.exit 1

server.listen port, '0.0.0.0', ->
  logger.debug "Listening on port #{port}"
