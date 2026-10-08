"""
main.py
-------
Pekiştirmeli öğrenme (Reinforcement Learning) ile kendi kendine
oynamayı öğrenen Yılan oyunu - giriş noktası.

Kullanım:
    python main.py play                  -> oyunu kendin oyna (ok tuşları)
    python main.py train                 -> yapay zekayı eğit (görsel, orta hız)
    python main.py train --fast          -> pencere göstermeden çok hızlı eğit
    python main.py train --episodes 500  -> 500 oyun eğitip dur
    python main.py watch                 -> eğitilmiş yapay zeka izle

Proje dosyaları:
    game.py            -> Pygame tabanlı oyun motoru + görselleştirme
    neural_network.py  -> Sıfırdan yazılmış sinir ağı (NumPy, backprop, Adam)
    agent.py            -> DQN algoritması (deneyim tekrarı, hedef ağ, epsilon-greedy)
    trainer.py          -> Eğitim / izleme döngüleri
    helper.py           -> Canlı eğitim grafiği (matplotlib)
"""

import argparse
import sys

# Windows konsollarında Türkçe karakterlerin (ı, ş, ğ, ç, ö, ü) doğru
# görünmesi için çıktıyı UTF-8'e zorla.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Pekiştirmeli öğrenmeli Yılan oyunu"
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    p_play = sub.add_parser("play", help="Oyunu kendin oyna")
    p_play.add_argument("--speed", type=int, default=12, help="Oyun hızı (kare/sn)")

    p_train = sub.add_parser("train", help="Yapay zekayı eğit")
    p_train.add_argument("--speed", type=int, default=80, help="Görsel modda eğitim hızı")
    p_train.add_argument("--fast", action="store_true", help="Pencere açmadan tam hızda eğit (çok daha hızlı öğrenir)")
    p_train.add_argument("--episodes", type=int, default=None, help="Kaç oyun eğitilsin (boş = süresiz)")
    p_train.add_argument("--no-plot", action="store_true", help="Canlı grafiği kapat")
    p_train.add_argument("--fresh", action="store_true", help="Kaldığı yerden değil, sıfırdan başla")

    p_watch = sub.add_parser("watch", help="Eğitilmiş yapay zekayı izle")
    p_watch.add_argument("--speed", type=int, default=20, help="İzleme hızı (kare/sn)")
    p_watch.add_argument("--model", type=str, default=None, help="Belirli bir model dosyası yolu")

    args = parser.parse_args()

    if args.mode == "play":
        from game import SnakeGame
        game = SnakeGame(render=True, human=True, speed=args.speed)
        game.hud_info = {"MOD": "INSAN"}
        print("Ok tuşlarıyla oyna. Çıkmak için pencereyi kapat.")
        try:
            while True:
                reward, done, score = game.play_step()
                if done:
                    print(f"Oyun bitti! Skor: {score}")
                    game.reset()
        except (KeyboardInterrupt, SystemExit):
            print("Görüşürüz!")

    elif args.mode == "train":
        import trainer
        trainer.train(
            render=not args.fast,
            speed=args.speed,
            episodes=args.episodes,
            plot_live=not args.no_plot and not args.fast,
            resume=not args.fresh,
        )

    elif args.mode == "watch":
        import trainer
        trainer.watch(speed=args.speed, model_path=args.model)


if __name__ == "__main__":
    main()
