# wmill sync 전용 경량 컨테이너. 호스트에 node 를 깔지 않으려고 둔다.
# 사용법은 README.md 참고.
FROM node:22-alpine
RUN npm i -g windmill-cli@1.730.0
WORKDIR /work
