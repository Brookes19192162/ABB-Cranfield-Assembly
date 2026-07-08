MODULE SimpleRight
    ! MIRRORED FOR RIGHT ARM (Inverted Y values, flipped orientations, and axis configurations)
    CONST robtarget Target_10:=[[70,-220,150],[0.066,0.842,-0.111,0.523],[0,0,0,4],[-101.94,9E9,9E9,9E9,9E9,9E9]];
    CONST robtarget Target_20:=[[270,-220,150],[0.066,0.842,-0.111,0.523],[0,0,0,4],[-101.94,9E9,9E9,9E9,9E9,9E9]];
    
    ! Tool definition for Right Arm
    PERS tooldata tGripper := [TRUE, [[0,0,100],[1,0,0,0]], [1,[0,0,1],[1,0,0,0],0,0,0]];
    
    PROC main()
        g_Init \Calibrate;
        g_GripIn;
        Forward;
    ENDPROC
    
    PROC Grip_Cycle()
        g_GripOut;
        WaitTime 0.5;
        g_GripIn;
        WaitTime 0.5;
    ENDPROC
    
    PROC Forward()
        ConfJ \On;
        ConfL \On;
        MoveJ Target_10, v100, fine, tGripper \WObj:=wobj0;
        Grip_Cycle;
        MoveL Target_20, v100, fine, tGripper \WObj:=wobj0;
        Grip_Cycle;
        MoveL Target_10, v100, fine, tGripper \WObj:=wobj0;
    ENDPROC
ENDMODULE