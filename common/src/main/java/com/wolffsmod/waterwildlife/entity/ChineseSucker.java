package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese sucker, Wimpelkarpfen, meunier chinois. Young ones carry a sail and dark bands. */
public class ChineseSucker extends WildFish
{
    public ChineseSucker(EntityType<? extends ChineseSucker> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_SUCKER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_sucker.";
    }
}
