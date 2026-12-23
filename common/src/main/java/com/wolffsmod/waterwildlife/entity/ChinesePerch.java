package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese perch, Chinesischer Barsch, perche chinoise. Lies in wait among water plants and eats nothing but live prey. */
public class ChinesePerch extends WildFish
{
    public ChinesePerch(EntityType<? extends ChinesePerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_perch.";
    }
}
