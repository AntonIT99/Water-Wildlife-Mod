package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Burbot, Quappe, lote. The only cod of fresh water, and it spawns under the ice. */
public class Burbot extends WildFish
{
    public Burbot(EntityType<? extends Burbot> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BURBOT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.burbot.";
    }
}
