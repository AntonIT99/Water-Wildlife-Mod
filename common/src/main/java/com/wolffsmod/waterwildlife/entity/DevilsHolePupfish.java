package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Devils Hole pupfish, Teufelsloch-Kärpfling, cyprinodon de Devils Hole. Lives in a single flooded cave in Nevada. */
public class DevilsHolePupfish extends WildFish
{
    public DevilsHolePupfish(EntityType<? extends DevilsHolePupfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DEVILS_HOLE_PUPFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.devils_hole_pupfish.";
    }
}
