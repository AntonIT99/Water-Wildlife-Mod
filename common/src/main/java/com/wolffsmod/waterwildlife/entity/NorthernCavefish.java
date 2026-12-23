package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Northern cavefish, Blinder Trugkärpfling, poisson aveugle des cavernes. Of Mammoth Cave in Kentucky. */
public class NorthernCavefish extends WildFish
{
    public NorthernCavefish(EntityType<? extends NorthernCavefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NORTHERN_CAVEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.northern_cavefish.";
    }
}
