package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden mahseer, Goldener Mahseer, mahseer doré. The large carp of the rivers of the Himalaya. */
public class GoldenMahseer extends WildFish
{
    public GoldenMahseer(EntityType<? extends GoldenMahseer> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_MAHSEER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_mahseer.";
    }
}
