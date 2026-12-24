package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese trumpetfish, Pazifischer Trompetenfisch, poisson-trompette. A long tube, brown or all yellow. */
public class ChineseTrumpetfish extends WildFish
{
    public ChineseTrumpetfish(EntityType<? extends ChineseTrumpetfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_TRUMPETFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_trumpetfish.";
    }
}
