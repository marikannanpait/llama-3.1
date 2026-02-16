#! /bin/bash

DIR=$(dirname $(readlink -f $0))
cd "$DIR" || exit 1

NODE_INDEX=$(hostname | rev | cut -d '-' -f 1 | rev)
WHISPER_HOST=$(curl -H "Metadata-Flavor:Google" http://metadata/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip 2>/dev/null | cut -d'(' -f1)

cat << EOF > config.coffee
_ = require 'lodash'

module.exports = (base) ->
  override =
    node_type: 'k8s'
    node_index: $NODE_INDEX
    max_sessions: ${MAX_SESSIONS:-34}

    server:
      url: "https://$APP_SERVER"
      token: "$SERVER_KEY"

    login_extras:
      data:
        url: "$CLUSTER_URL"
        url_token: "$URL_TOKEN"
        host: "$WHISPER_HOST"

  _.defaultsDeep {}, override, base
EOF
