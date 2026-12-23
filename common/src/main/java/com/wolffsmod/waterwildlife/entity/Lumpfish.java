package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lumpfish, Seehase, lompe. Holds on to rocks by a suction disc. The small ones are males in orange-red. */
public class Lumpfish extends WildFish
{
    public Lumpfish(EntityType<? extends Lumpfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LUMPFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lumpfish.";
    }
}
