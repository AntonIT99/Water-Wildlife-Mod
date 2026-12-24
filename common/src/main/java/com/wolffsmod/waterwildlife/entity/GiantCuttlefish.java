package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant cuttlefish, Australische Riesensepia, seiche géante. The largest cuttlefish; males display in violet and blue. */
public class GiantCuttlefish extends WildFish
{
    public GiantCuttlefish(EntityType<? extends GiantCuttlefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_CUTTLEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_cuttlefish.";
    }
}
