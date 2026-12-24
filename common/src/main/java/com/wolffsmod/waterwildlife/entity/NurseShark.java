package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nurse shark, Ammenhai, requin-nourrice. Sleeps under ledges by day and sucks its prey out of holes at night. */
public class NurseShark extends WildFish
{
    public NurseShark(EntityType<? extends NurseShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NURSE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nurse_shark.";
    }
}
