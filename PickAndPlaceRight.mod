MODULE PickAndPlaceRight
    PERS robtarget pick_target := [[512.00,-55.00,40.00],[0,1,0,0],[1, 2, -2, 4],[-109,9E9,9E9,9E9,9E9,9E9]];
    PERS robtarget place_target := [[415.00,-150.00,50.00],[0,1,0,0],[1, 2, -2, 4],[-109,9E9,9E9,9E9,9E9,9E9]];
    CONST num APPROACH_Z := 50;
    VAR speeddata speed := v100;
    PERS robtarget HOME_POS := [[70,-220,150],[0.066,0.842,-0.111,0.523],[0,0,0,4],[-101.94,9E9,9E9,9E9,9E9,9E9]];
    PERS tooldata tGripper := [TRUE, [[0,0,100],[1,0,0,0]], [1,[0,0,1],[1,0,0,0],0,0,0]];

    PERS var wait_for = 0;
    PERS syncident ready_sync;
    PERS syncident pick_sync;
    PERS syncident place_sync;

    VAR robtarget p_temp_x;
    VAR robtarget p_temp_y;
    VAR robtarget p_temp_z;
    VAR robtarget approach_pos;
    VAR robtarget last_pos;
    VAR robtarget pSolvedTarget;
    VAR jointtarget jTemp;

    PROC MoveXYZ(robtarget start, robtarget tgt, speeddata spd)
        p_temp_x := start;
        p_temp_x.trans.x := tgt.trans.x;
        p_temp_y := p_temp_x;
        p_temp_y.trans.y := tgt.trans.y;
        p_temp_z := p_temp_y;
        p_temp_z.trans.z := tgt.trans.z;       ! Step 3: lower Z first
        MoveJ p_temp_x, spd, z50, tGripper\WObj:=wobj0;
        MoveL p_temp_y, spd, z50, tGripper\WObj:=wobj0;
        MoveL p_temp_z, spd, fine, tGripper\WObj:=wobj0;  ! Arrive at correct Z
        MoveJ tgt,      spd, fine, tGripper\WObj:=wobj0;
    ENDPROC

    PROC MoveZYX(robtarget start, robtarget tgt, speeddata spd)
        p_temp_x := start;
        p_temp_x.trans.z := start.trans.z + APPROACH_Z;
        p_temp_y := p_temp_x;
        p_temp_y.trans.y := tgt.trans.y;
        p_temp_y.trans.x := tgt.trans.x;
        MoveL p_temp_x, spd, z50, tGripper\WObj:=wobj0;
        MoveL p_temp_y, spd, z50, tGripper\WObj:=wobj0;
        MoveJ tgt,      spd, fine, tGripper\WObj:=wobj0;
    ENDPROC

    PROC Pick(speeddata spd)
        g_GripOut;
        MoveL pick_target,  spd, fine, tGripper\WObj:=wobj0;
        g_GripIn;
        WaitTime 0.5;
        MoveJ approach_pos, spd, fine, tGripper\WObj:=wobj0;
    ENDPROC

    PROC Place(speeddata spd)
        MoveL place_target, spd, fine, tGripper\WObj:=wobj0;
        g_GripOut;
        WaitTime 0.5;
        MoveJ approach_pos, spd, fine, tGripper\WObj:=wobj0;
    ENDPROC

    PROC Move_and_Pick()
        approach_pos := pick_target;
        approach_pos.trans.z := pick_target.trans.z + APPROACH_Z;
        MoveXYZ HOME_POS, approach_pos, speed;
        Pick speed;
    ENDPROC

    PROC Move_and_Place()
        last_pos := approach_pos;
        approach_pos := place_target;
        approach_pos.trans.z := place_target.trans.z + APPROACH_Z;
        MoveZYX last_pos, approach_pos, speed;
        Place speed;
    ENDPROC

    PROC Pick_and_Place()
        IF wait_for = 0 THEN !mvoving simutaneously
            Move_and_Pick
            WaitSyncTask pick_sync [T_ROB_L,T_ROB_R]
            Move_and_Place
            WaitSyncTask place_sync [T_ROB_L,T_ROB_R]
        ELSEIF wait_for = 1 THEN !This arm remains still for the other to pick, then moves to pick while the other places
            WaitSyncTask pick_sync [T_ROB_L,T_ROB_R]
            Move_and_Pick
            WaitSyncTask place_sync [T_ROB_L,T_ROB_R]
            Move_and_Place
        ELSEIF wait_for = 2 THEN !This arm remains still for the other arm to complete its pick and place
            WaitSyncTask pick_sync [T_ROB_L,T_ROB_R]
            WaitSyncTask place_sync [T_ROB_L,T_ROB_R]
            Move_and_Pick
            Move_and_Place
        ELSEIF wait_for = 3 THEN !This arm moves simutaneously to pick, but then waits to place
            Move_and_Pick
            WaitSyncTask pick_sync [T_ROB_L,T_ROB_R]
            WaitSyncTask place_sync [T_ROB_L,T_ROB_R]
            Move_and_Place
        ELSE
            WaitSyncTask pick_sync [T_ROB_L,T_ROB_R]
            WaitSyncTask place_sync [T_ROB_L,T_ROB_R]
        ENDIF
        MoveZYX approach_pos, HOME_POS, speed;
    ENDPROC

    PROC Main()
        ConfL \Off;
        ConfJ \Off;
        g_Init \Calibrate;
        MoveJ HOME_POS, speed, fine, tGripper\WObj:=wobj0;
        WaitSyncTask ready_sync, [T_ROB_L,T_ROB_R]
        Pick_and_Place;
    ENDPROC

ENDMODULE