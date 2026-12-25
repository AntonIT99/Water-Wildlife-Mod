package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Piraiba, Piraiba, piraïba. The largest catfish of the Amazon. */
public class Piraiba extends WildFish
{
    public Piraiba(EntityType<? extends Piraiba> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PIRAIBA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.piraiba.";
    }
}
