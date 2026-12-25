package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese mitten crab, Chinesische Wollhandkrabbe, crabe chinois. Grows up in rivers and walks back to the sea to breed. */
public class ChineseMittenCrab extends WildWalker
{
    public ChineseMittenCrab(EntityType<? extends ChineseMittenCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_MITTEN_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_mitten_crab.";
    }
}
