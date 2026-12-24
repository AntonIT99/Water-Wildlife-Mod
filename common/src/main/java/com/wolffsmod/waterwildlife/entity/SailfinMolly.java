package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sailfin molly, Breitflossenkärpfling, molly à voile. Males court beneath the surface of warm marshes with a raised sail. */
public class SailfinMolly extends WildFish
{
    public SailfinMolly(EntityType<? extends SailfinMolly> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SAILFIN_MOLLY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sailfin_molly.";
    }
}
