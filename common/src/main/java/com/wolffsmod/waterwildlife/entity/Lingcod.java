package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lingcod, Lengdorsch, morue-lingue. Neither a ling nor a cod. */
public class Lingcod extends WildFish
{
    public Lingcod(EntityType<? extends Lingcod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LINGCOD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lingcod.";
    }
}
