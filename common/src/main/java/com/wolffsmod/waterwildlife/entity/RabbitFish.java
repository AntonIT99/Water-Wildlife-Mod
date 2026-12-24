package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rabbit fish, Seekatze, chimère commune. A chimaera with green eyes and a tail like a whip. */
public class RabbitFish extends WildFish
{
    public RabbitFish(EntityType<? extends RabbitFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RABBIT_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rabbit_fish.";
    }
}
