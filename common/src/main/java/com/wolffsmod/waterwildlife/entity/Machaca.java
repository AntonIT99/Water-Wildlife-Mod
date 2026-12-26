package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Machaca, Machaca, Machaca. */
public class Machaca extends WildFish
{
    public Machaca(EntityType<? extends Machaca> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MACHACA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.machaca.";
    }
}
