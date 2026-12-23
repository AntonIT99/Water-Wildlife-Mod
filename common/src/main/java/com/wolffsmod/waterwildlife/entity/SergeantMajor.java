package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sergeant major, Sergeant-Major, sergent-major. The striped damselfish over every reef of the warm Atlantic. */
public class SergeantMajor extends WildFish
{
    public SergeantMajor(EntityType<? extends SergeantMajor> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SERGEANT_MAJOR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sergeant_major.";
    }
}
