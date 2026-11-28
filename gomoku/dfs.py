from math import *
import numpy as np

class DFSPlayer():
    def __init__(self, board_size=5):
        
        self.column = board_size
        self.row = board_size

        self.ai_trace = []  # AI
        self.human_trace = []  # human
        self.all_trace = []  # all

        self.all_ = []  # all points on the board
        for i in range(self.column+1):
            for j in range(self.row+1):
                self.all_.append((i, j))

        self.next_point = [0, 0]  # best next move for the AI

        self.ratio = 1  # attack coefficient: >1 offensive, <1 defensive
        self.depth = 3  # search depth, must be odd. If even, the evaluation scores the opponent's best position after that many moves rather than the AI's own, so the chosen move is not necessarily the best; this is a limitation of the evaluation function


        # evaluation scores for stone patterns
        self.shape_score = [(50, (0, 1, 1, 0, 0)),
                    (50, (0, 0, 1, 1, 0)),
                    (200, (1, 1, 0, 1, 0)),
                    (500, (0, 0, 1, 1, 1)),
                    (500, (1, 1, 1, 0, 0)),
                    (5000, (0, 1, 1, 1, 0)),
                    (5000, (0, 1, 0, 1, 1, 0)),
                    (5000, (0, 1, 1, 0, 1, 0)),
                    (5000, (1, 1, 1, 0, 1)),
                    (5000, (1, 1, 0, 1, 1)),
                    (5000, (1, 0, 1, 1, 1)),
                    (5000, (1, 1, 1, 1, 0)),
                    (5000, (0, 1, 1, 1, 1)),
                    (50000, (0, 1, 1, 1, 1, 0)),
                    (99999999, (1, 1, 1, 1, 1))]


    def get_action(self, s=None):
        global cut_count   # count of pruned branches
        cut_count = 0
        global search_count   # count of searched nodes
        search_count = 0
        self.negamax(True, self.depth, -99999999, 99999999)
        # print("branches pruned this search: " + str(cut_count))
        # print("nodes searched this search: " + str(search_count))
        return self.next_point[0], self.next_point[1]


    # negamax search with alpha-beta pruning
    def negamax(self, is_ai, depth, alpha, beta):
        # stop if the game is over or the recursion depth limit is reached
        if self.game_win(self.ai_trace) or self.game_win(self.human_trace) or depth == 0:
            return self.evaluation(is_ai)

        blank_list = list(set(self.all_).difference(set(self.all_trace)))
        self.order(blank_list)   # order the search to improve pruning efficiency
        # loop over every candidate move
        for next_step in blank_list:

            global search_count
            search_count += 1

            # skip positions with no neighbouring stone to reduce computation
            if not self.has_neightnor(next_step):
                continue

            if is_ai:
                self.ai_trace.append(next_step)
            else:
                self.human_trace.append(next_step)
            self.all_trace.append(next_step)

            value = -self.negamax(not is_ai, depth - 1, -beta, -alpha)
            if is_ai:
                self.ai_trace.remove(next_step)
            else:
                self.human_trace.remove(next_step)
            self.all_trace.remove(next_step)

            if value > alpha:

                # print(str(value) + "alpha:" + str(alpha) + "beta:" + str(beta))
                # print(self.all_trace)
                if depth == self.depth:
                    self.next_point[0] = next_step[0]
                    self.next_point[1] = next_step[1]
                # alpha-beta cutoff
                if value >= beta:
                    global cut_count
                    cut_count += 1
                    return beta
                alpha = value

        return alpha


    #  positions next to the last move are the most likely best moves
    def order(self, blank_list):
        last_pt = self.all_trace[-1]
        for item in blank_list:
            for i in range(-1, 2):
                for j in range(-1, 2):
                    if i == 0 and j == 0:
                        continue
                    if (last_pt[0] + i, last_pt[1] + j) in blank_list:
                        blank_list.remove((last_pt[0] + i, last_pt[1] + j))
                        blank_list.insert(0, (last_pt[0] + i, last_pt[1] + j))


    def has_neightnor(self, pt):
        for i in range(-1, 2):
            for j in range(-1, 2):
                if i == 0 and j == 0:
                    continue
                if (pt[0] + i, pt[1]+j) in self.all_trace:
                    return True
        return False


    # evaluation function
    def evaluation(self, is_ai):
        total_score = 0

        if is_ai:
            my_list = self.ai_trace
            enemy_list = self.human_trace
        else:
            my_list = self.human_trace
            enemy_list = self.ai_trace

        # compute own score
        score_all_arr = []  # positions of scoring shapes, used to double the score when shapes intersect
        my_score = 0
        for pt in my_list:
            m = pt[0]
            n = pt[1]
            my_score += self.cal_score(m, n, 0, 1, enemy_list, my_list, score_all_arr)
            my_score += self.cal_score(m, n, 1, 0, enemy_list, my_list, score_all_arr)
            my_score += self.cal_score(m, n, 1, 1, enemy_list, my_list, score_all_arr)
            my_score += self.cal_score(m, n, -1, 1, enemy_list, my_list, score_all_arr)

        #  compute the opponent's score and subtract it
        score_all_arr_enemy = []
        enemy_score = 0
        for pt in enemy_list:
            m = pt[0]
            n = pt[1]
            enemy_score += self.cal_score(m, n, 0, 1, my_list, enemy_list, score_all_arr_enemy)
            enemy_score += self.cal_score(m, n, 1, 0, my_list, enemy_list, score_all_arr_enemy)
            enemy_score += self.cal_score(m, n, 1, 1, my_list, enemy_list, score_all_arr_enemy)
            enemy_score += self.cal_score(m, n, -1, 1, my_list, enemy_list, score_all_arr_enemy)

        total_score = my_score - enemy_score*self.ratio*0.1

        return total_score


    # score calculation in each direction
    def cal_score(self, m, n, x_decrict, y_derice, enemy_list, my_list, score_all_arr):
        add_score = 0  # bonus score
        # in each direction, keep only the highest-scoring shape
        max_score_shape = (0, None)

        # if this point already has a scoring shape in this direction, do not count it again
        for item in score_all_arr:
            for pt in item[1]:
                if m == pt[0] and n == pt[1] and x_decrict == item[2][0] and y_derice == item[2][1]:
                    return 0

        # search for scoring shapes on both sides of the point
        for offset in range(-5, 1):
            # offset = -2
            pos = []
            for i in range(0, 6):
                if (m + (i + offset) * x_decrict, n + (i + offset) * y_derice) in enemy_list:
                    pos.append(2)
                elif (m + (i + offset) * x_decrict, n + (i + offset) * y_derice) in my_list:
                    pos.append(1)
                else:
                    pos.append(0)
            tmp_shap5 = (pos[0], pos[1], pos[2], pos[3], pos[4])
            tmp_shap6 = (pos[0], pos[1], pos[2], pos[3], pos[4], pos[5])

            for (score, shape) in self.shape_score:
                if tmp_shap5 == shape or tmp_shap6 == shape:
                    # if tmp_shap5 == (1,1,1,1,1):
                    #     # print('wwwwwwwwwwwwwwwwwwwwwwwwwww')
                    if score > max_score_shape[0]:
                        max_score_shape = (score, ((m + (0+offset) * x_decrict, n + (0+offset) * y_derice),
                                                (m + (1+offset) * x_decrict, n + (1+offset) * y_derice),
                                                (m + (2+offset) * x_decrict, n + (2+offset) * y_derice),
                                                (m + (3+offset) * x_decrict, n + (3+offset) * y_derice),
                                                (m + (4+offset) * x_decrict, n + (4+offset) * y_derice)), (x_decrict, y_derice))

        # add a bonus when two shapes intersect (e.g. two open threes), except for single stones
        if max_score_shape[1] is not None:
            for item in score_all_arr:
                for pt1 in item[1]:
                    for pt2 in max_score_shape[1]:
                        if pt1 == pt2 and max_score_shape[0] > 10 and item[0] > 10:
                            add_score += item[0] + max_score_shape[0]

            score_all_arr.append(max_score_shape)

        return add_score + max_score_shape[0]


    def game_win(self, list):
        for m in range(self.column):
            for n in range(self.row):

                if n < self.row - 4 and (m, n) in list and (m, n + 1) in list and (m, n + 2) in list and (
                        m, n + 3) in list and (m, n + 4) in list:
                    return True
                elif m < self.row - 4 and (m, n) in list and (m + 1, n) in list and (m + 2, n) in list and (
                            m + 3, n) in list and (m + 4, n) in list:
                    return True
                elif m < self.row - 4 and n < self.row - 4 and (m, n) in list and (m + 1, n + 1) in list and (
                            m + 2, n + 2) in list and (m + 3, n + 3) in list and (m + 4, n + 4) in list:
                    return True
                elif m < self.row - 4 and n > 3 and (m, n) in list and (m + 1, n - 1) in list and (
                            m + 2, n - 2) in list and (m + 3, n - 3) in list and (m + 4, n - 4) in list:
                    return True
        return False

