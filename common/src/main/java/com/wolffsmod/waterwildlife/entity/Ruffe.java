package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ruffe, Kaulbarsch, grémille. A small perch of murky ground that feels its prey. */
public class Ruffe extends WildFish
{
    public Ruffe(EntityType<? extends Ruffe> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RUFFE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ruffe.";
    }
}
