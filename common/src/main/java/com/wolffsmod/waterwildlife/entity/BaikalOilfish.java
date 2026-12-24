package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Baikal oilfish, Großer Baikal-Ölfisch, golomianka. See-through fish of Lake Baikal, more than a quarter of it fat. */
public class BaikalOilfish extends WildFish
{
    public BaikalOilfish(EntityType<? extends BaikalOilfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BAIKAL_OILFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.baikal_oilfish.";
    }
}
