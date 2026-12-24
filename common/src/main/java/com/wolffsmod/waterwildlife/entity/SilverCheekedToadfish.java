package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver-cheeked toadfish, Hasenkopf-Kugelfisch, poisson-ballon à bande argentée. Its flesh kills, and its beak cuts through fingers. */
public class SilverCheekedToadfish extends WildFish
{
    public SilverCheekedToadfish(EntityType<? extends SilverCheekedToadfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_CHEEKED_TOADFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_cheeked_toadfish.";
    }
}
