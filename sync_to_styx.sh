#!/usr/bin/env bash
rsync -avz --include='*.py' --exclude='*' \
  /Users/lpabon/Dropbox/Stanford/Research/el-for-nets/ \
  luis@styx-asl.stanford.edu:~/el-for-nets/
