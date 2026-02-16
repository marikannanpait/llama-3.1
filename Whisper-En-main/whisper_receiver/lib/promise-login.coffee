Promise = require 'bluebird'
request = require 'superagent'
_ = require 'lodash'

module.exports = (host, params, timeout) ->
  if _.isObject host
    params = host.params ? {}
    params.token = host.token if host.token?
    timeout = host.timeout
    host = host.host
  else
    params = token: params if _.isString params
    params ?= {}

  return Promise.reject 'Missing host!' unless host?
  return Promise.reject 'Missing token!' unless params.token?

  url = "#{host}/api/login"
  url = "https://#{url}" unless url.match /^http/

  timeout ?= 5000

  Promise.resolve request.post(url).send(params).timeout(timeout).retry(0)
         .then (result) ->
           if (ct = result?.headers?['content-type'])? and
               ct.match(/^application\/json/) and
               _.isObject(result.body) and
               !result.body.error? and
               result.body.success
             session = result.body.content
             if _.isObject(session) and
                _.isString(session.id) and
                _.isString(session.secret)
               session
             else
               Promise.reject 'Login failed (session).'
           else
             Promise.reject 'API error'
